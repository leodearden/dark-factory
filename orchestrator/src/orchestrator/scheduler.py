"""Task selection and dispatch; the module lock table it drives lives in ``orchestrator/src/orchestrator/lock_table.py``."""

from __future__ import annotations

import asyncio
import enum
import hashlib
import json
import logging
import math
import random
import re
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypeVar,
    overload,
    runtime_checkable,
)

from shared import safe_io
from shared.account_reserve import WorkClass
from shared.capability_manifest import CHECK_SUBJECT_FIELD
from shared.cli_invoke import is_server_error_status
from shared.declared_checks import declared_checks
from shared.locking import (
    files_to_modules,
    normalize_lock,
)
from shared.mcp_envelope import (
    EnvelopeParseError,
    EnvelopeShape,
    parse_tool_result,
    tool_error_text,
    tool_text_blocks,
)
from shared.mcp_idempotency import maybe_inject_client_op_id
from shared.project_layout import scheduler_state_json
from shared.psi import PsiSample, read_psi_sample
from shared.scheduler_state import (
    OverrideRecord,
    ParkRecord,
    PinQueueEntry,
    RequeueCooldown,
    SchedulerStateSnapshot,
)
from shared.status_paging import (
    StatusPage,
    read_status_page,
    status_page_arguments,
    walk_status_pages,
)
from shared.task_claimant import has_live_claimant, is_stranded_blocked
from shared.task_fields import dependency_ids
from shared.task_metadata import Milestone
from shared.task_metadata_wire import coerce_task_metadata
from shared.task_read import (
    TaskAbsent,
    TaskFound,
    TaskRead,
    TaskReadFailed,
    parse_get_task_result,
)
from shared.task_statuses import TaskStatus
from shared.task_submit import (
    SubmitFailed,
    SubmitOutcome,
    looks_like_task_id,
    parse_submit_task_result,
)

from orchestrator import git_ops
from orchestrator.age_anchors import AgeAnchor, AgeAnchors
from orchestrator.already_landed_tick_view import (
    AlreadyLandedGate,
    AlreadyLandedTickView,
    PendingEscalationsByTask,
)
from orchestrator.anchor_coverage_gate import AnchorCoverageGate
from orchestrator.blocker_liveness import LockWorld
from orchestrator.config import (
    DEFAULT_TIER,
    PRIORITY_RANK,
    PRIORITY_TIERS,
    TIER_BASE,
    TIER_WIDTH,
    OrchestratorConfig,
    PsiAdmissionConfig,
    coerce_tier,
)
from orchestrator.delivered_check_owner import derive_check_owner
from orchestrator.delivered_checks import DeliveredCheckResult, run_delivered_check
from orchestrator.dependency_verdict import (
    DepKind,
    DepState,
    DepsVerdict,
    deps_verdict,
    task_external_deps,
)
from orchestrator.deploy_state import awaits_scheduled_restart
from orchestrator.dispatch_row import FreshRow, refresh_dispatch_row
from orchestrator.early_start_selection import (
    Competitor,
    EarlyStartCandidate,
    EarlyStartClaim,
    EarlyStartHolds,
    EarlyStartRefusal,
    EarlyStartRefusalReason,
    EarlyStartSelection,
    EarlyStartShortlist,
    PairReads,
    StepReads,
    branch_admits,
    check_refusal,
    higher_tier_blocker,
    judged_row,
    picture_deps_verdict,
)
from orchestrator.eligibility_clock import EligibilityClock, EligibilityClockStore, SeedSource
from orchestrator.event_store import EventStore, EventType
from orchestrator.first_eligible_seed import first_dispatches, seed_stamps
from orchestrator.fm_retry import fm_retry_backoffs
from orchestrator.hold_history import HoldHistory
from orchestrator.id_tie_break import id_tie_break
from orchestrator.lock_table import (
    ModuleLockTable,
    UncontestedAcquisition,
    one_holder_per_key,
)
from orchestrator.main_health_fix_owner import is_main_health_fix
from orchestrator.mcp_lifecycle import ORCHESTRATOR_MCP_IDENTITY, mcp_call
from orchestrator.module_charter import derive_modules, sanitize_files_for_persist
from orchestrator.overrides import OverrideRow, OverrideSource, OverrideStore
from orchestrator.park_eviction_requests import ParkEvictionRequestStore
from orchestrator.park_refusal import ParkRefusalEpisodes, is_park_refusal
from orchestrator.pause_policy import PauseClass, PausePolicy, policy_for
from orchestrator.pending_age import AnchorReading, read_pending_age
from orchestrator.pin_reservation import (
    Blocker,
    ParkPriority,
    PinBlockedLimiter,
    PinOrder,
    ReservationSource,
    park_rank,
    pin_release_reason,
    priority_payload,
    rank_payload,
)
from orchestrator.recovery_emission import (
    LeaveReason,
    RecoverySite,
    RecoveryVetoStreakTracker,
    as_ageable_records,
    build_recovery_payload,
    emit_recovery_event,
    escalation_ages_secs,
    pin_buckets,
    render_shape,
    should_emit_event,
    veto_signature,
)
from orchestrator.recovery_pins import records_pin_blocked_recovery
from orchestrator.requeue_cause import RequeueCause
from orchestrator.reserve_dispatch_hold import (
    ReserveHold,
    ReserveHoldTick,
    ReserveRefusalQuery,
    dispatch_work_class,
    reserve_hold,
)
from orchestrator.run_slots import DispatchScope
from orchestrator.scheduler_priority_lookup import LookupPins, last_written_tiers
from orchestrator.scheduler_reads import (
    DeliveredCheckSweep,
    DepStatusRead,
    ErroredDep,
    ExternalStatusRead,
    OverrideRead,
    PriorityRead,
    TerminalRecordRead,
    index_tasks,
    is_unpending_watchdog_pin,
)
from orchestrator.sentinel_l1 import file_sentinel_l1, resolve_sentinel_l1
from orchestrator.starvation_cap import CapReport, cap_report, sync_cap_l1
from orchestrator.starvation_state import WatchdogState
from orchestrator.starvation_watchdog import (
    AUTO_PIN_CAP_SENTINEL,
    STARVATION_WATCHDOG_ROLE,
    CandidateFacts,
    Finding,
    ParkBlock,
    PinOutcome,
    StarvationDisposition,
    classify,
    escalation_text,
)
from orchestrator.streaks import StreakCounter, StreakRegistry
from orchestrator.strict_event_reads import task_ids_with_event
from orchestrator.task_picture import TaskPicture
from orchestrator.task_priority import TaskPriority
from orchestrator.task_status import ACTIVE_TASK_STATUSES, TERMINAL_STATUSES
from orchestrator.time_sources import resolve_monotonic_time_source, resolve_wall_time_source
from orchestrator.timed_gates import timed_gates
from orchestrator.work_product import (
    BranchWork,
    WorkProductProbe,
    WorkProductSnapshot,
    read_branch_work,
)

if TYPE_CHECKING:
    # Task 2408 mechanism 2: the scheduler only ever calls read-only methods
    # (get_by_task) on an injected EscalationQueue instance (harness.py wires
    # the real one at startup) — no runtime import needed, avoiding a
    # scheduler<->escalation module-load coupling.
    from escalation.models import Escalation
    from escalation.queue import EscalationQueue

# Geometric emission schedule for per-task diagnostics that can repeat every
# tick: task_skipped under an "effectively infinite" skip threshold (>= the
# value below) and reservation_install_blocked.  Emitting only at these counts
# keeps the event store from flooding for tasks that perpetually lose a race.
_INF_SKIP_THRESHOLD: int = 1000
_GEOMETRIC_EMIT_COUNTS: frozenset[int] = frozenset({1, 10, 100, 1000, 10000})

# set_task_status transient-failure retry attempt count and backoff schedule
# come from the shared orchestrator.fm_retry.fm_retry_backoffs() (task 2706)
# so this loop spans fm's own restart window instead of a too-small,
# independently-guessed budget — see orchestrator/src/orchestrator/fm_retry.py.

# Dispatch-admission gate (task 2328, DA3) rate-limit window for the
# "deferring heavy dispatch" and "PSI unreadable" WARNING logs.  Mirrors
# harness.py's _PAUSED_IDLE_LOG_SECS so sustained saturation doesn't flood
# journald while the per-tick dispatch_deferred event still fires every tick.
_DISPATCH_DEFERRED_LOG_SECS: float = 180.0

# Delivered-check gate (task 2580, reviewer_comprehensive amendment): bounds
# the WARNING-level diagnostic log for a dep whose check(s) stay ERRORED
# (git/script error, malformed descriptor) across many consecutive sweeps.
# Mirrors _DISPATCH_DEFERRED_LOG_SECS's split above — the *log* line is
# bounded/rate-limited, never the underlying behavior: the runner still
# re-evaluates an ERRORED dep on EVERY sweep (no backoff), so a fix landing
# on main is picked up the very next tick (row 7 self-heal).
_DELIVERED_CHECK_ERROR_LOG_THRESHOLD: int = 20

# fm-read-storm escalation (task 2704, survey finding C3): consecutive
# fm-unreadable dispatch ticks before the storm-escape L1 fires. Sized to
# clear a routine ~15s fm restart (a handful of ticks) while still catching
# a wedged/crash-looping fm. Module-level (not config-schema) so it can be
# tuned here without a schema migration.
_FM_READ_FAILURE_ESCALATION_THRESHOLD: int = 12

# EASY-backfill (task 3823 / PRD C7) live-grant map ceiling.  A LEAK
# BACKSTOP, not a policy limit: one entry per back-filled dispatch that has
# not yet released, and max_concurrent_tasks keeps the real population orders
# of magnitude below this.  It exists because a grant whose owner never
# releases in this process era (crash, lost release) would otherwise pin an
# entry forever.  Same discipline as the predictor's bounded live-open map.
_BACKFILL_GRANTS_MAX: int = 512

# EASY-backfill overstay-rate escalation (task 3823 / PRD C7, INV-4).  The
# model measured a 7-9% overstay rate at safety x2.5
# (plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md:254-255),
# so a SUSTAINED rate ~3x that means the predictor has drifted or the factor
# is wrong — a finding, not an incident.  A rate, not a per-breach alarm:
# individual overstays are the model working as designed, and one event each
# is exactly the storm INV-4 forbids.
_BACKFILL_OVERSTAY_RATE_THRESHOLD: float = 0.25
# Denominator floor — the minimum WINDOW FILL below which no rate is claimed.
# A 1-of-1 breach is noise, not a rate; 8 is reachable within days at the
# modelled 23-122 grants/30d.
_BACKFILL_OVERSTAY_MIN_GRANTS: int = 8
# The rate is measured over a bounded window of the most recent SETTLEMENTS,
# not over lifetime totals.  A lifetime ratio never decays: after an operator
# raises backfill_safety_factor and resolves the L1, a lifetime rate stays
# above the threshold for roughly 3x more clean grants than the breaches it
# accumulated, so the next single overstay re-files an L1 blaming a mis-tune
# the retune already fixed — repeat churn on a signal the operator cannot
# clear.  A window also lets the escalation mean "currently mis-tuned" rather
# than "was mis-tuned at some point in this process era".  64 is ~8x the floor,
# so the floor still gates a genuinely partial sample and a settled era is
# fully flushed within one window.
_BACKFILL_OUTCOME_WINDOW: int = 64
# Dedup key, mirroring _FM_READ_STORM_SENTINEL: one open L1 per episode.
_BACKFILL_OVERSTAY_SENTINEL: str = '__backfill_overstay_rate__'

# Sentinel distinguishing "caller omitted this claimant kwarg" (default,
# leave the wire argument absent) from "caller explicitly passed None"
# (clear) on Scheduler.set_task_claimant (task 2188, PRD
# task-status-authority C4/D4). A bare ``None`` default could not
# distinguish these two cases since ``None`` IS the clear value.
_CLAIMANT_ABSENT = object()


def _maybe_kwargs(sentinel: object, **pairs: object) -> dict:
    """Return only the *pairs* entries whose value is not *sentinel*.

    Small shared shape for the tri-state (untouched / clear / set)
    kwarg-forwarding pattern used by both ``set_task_status`` (sentinel
    ``None``) and ``set_task_claimant`` (sentinel ``_CLAIMANT_ABSENT``)
    below (task 2188) — kept local to this module rather than shared with
    the interceptor/MCP-tools layers, since each layer needs its own
    sentinel (JSON cannot carry Python's ``_UNSET`` object across the wire).
    """
    return {k: v for k, v in pairs.items() if v is not sentinel}


logger = logging.getLogger(__name__)

__all__ = [
    'normalize_lock',
    'files_to_modules',
    'McpSessionLike',
    'RequeueLane',
    'RequeueRecord',
    'TaskAssignment',
    'Scheduler',
    'SetTaskStatusRejected',
    'TerminalExitRejection',
    'DoneGateRejection',
    'ProvenanceValidationRejection',
    'StaleEvidenceRejection',
    'ExternalResolverError',
    'extract_rejection',
    'extract_structured_rejection',
    'is_transient_rejection',
    'is_transient_api_requeue',
    'transient_api_error_status',
]


# Non-terminal but non-candidate statuses for the starvation watchdog GC.
# Tasks in these states leave the dispatch-eligible candidate pool without
# going terminal, so the dispatch-site resolve and the _stale_ids sweep would
# never fire for them.  The GC backstop uses this set to auto-resolve any open
# starvation-watchdog INFO escalation when a task moves to one of these states.
_STARVATION_NON_ELIGIBLE = frozenset(
    {'blocked', 'deferred', 'review', 'merge-deferred'}
)


class SetTaskStatusRejected(Exception):
    """Base class for non-transient set_task_status rejections.

    Catch this to handle the whole family (terminal-exit, phantom-done,
    provenance) uniformly. Subclasses carry typed fields for callers that
    need to react to a specific kind. Callers that previously relied on
    the silent-WARNING-and-return behaviour must now wrap the call.
    """

    def __init__(
        self,
        task_id: str,
        error_code: str,
        raw: str,
        message: str | None = None,
        *,
        old_status: str | None = None,
        target_status: str | None = None,
    ):
        self.task_id = task_id
        self.error_code = error_code
        self.raw = raw
        self.old_status = old_status
        self.target_status = target_status
        super().__init__(
            message
            or f'set_task_status({task_id!r}) rejected: {error_code} — {raw}'
        )

    @property
    def attempted_transition(self) -> str:
        return f"{self.old_status or 'unknown'} -> {self.target_status or 'unknown'}"

    @property
    def row_already_terminal(self) -> bool:
        """The refusal reports the row already terminal: the write lost a race, not a stuck row."""
        return self.old_status in TERMINAL_STATUSES


class TerminalExitRejection(SetTaskStatusRejected):
    """Server's terminal-exit gate refused a non-terminal write because the row is terminal.

    Raised only when the rejection is a logical contradiction (caller asked
    for a non-terminal status with no reopen_reason on a terminal row).
    Callers that need to write 'pending' / 'blocked' / 'in-progress' must
    catch this and decide whether to reopen explicitly or accept the
    terminal state. The most important caller is
    ``workflow._mark_blocked`` which uses the exception as the trip-wire
    to detect an out-of-band ``update_task(status='done')`` bypass.
    """

    def __init__(self, task_id: str, old_status: str, target_status: str, raw: str):
        super().__init__(
            task_id=task_id,
            error_code='terminal_exit_rejected',
            raw=raw,
            message=(
                f'set_task_status({task_id!r}, {target_status!r}) refused: '
                f'task is currently {old_status!r} (terminal-exit gate)'
            ),
            old_status=old_status,
            target_status=target_status,
        )


class DoneGateRejection(SetTaskStatusRejected):
    """Phantom-done gate refused: ``metadata.files`` lists missing paths.

    Raised when fused-memory returns ``error == 'done_gate_missing_files'``.
    The workflow's happy-path handler catches this, logs honestly, and
    routes the task to ``_mark_blocked`` so the architect's claim does not
    silently disagree with the persistence layer.
    """

    def __init__(self, task_id: str, missing_files: list[str], raw: str):
        self.missing_files = list(missing_files)
        super().__init__(
            task_id=task_id,
            error_code='done_gate_missing_files',
            raw=raw,
            message=(
                f'set_task_status({task_id!r}, "done") refused: '
                f'phantom-done gate — missing files: {missing_files!r}'
            ),
            target_status='done',
        )


class ProvenanceValidationRejection(SetTaskStatusRejected):
    """done_provenance validation refused the transition.

    Raised for both ``done_provenance_required`` and
    ``done_provenance_invalid`` (unresolved commit, branch-only SHA, etc).
    The error_code field distinguishes the two server-side codes.
    """

    def __init__(self, task_id: str, error_code: str, raw: str):
        super().__init__(
            task_id=task_id,
            error_code=error_code,
            raw=raw,
            message=(
                f'set_task_status({task_id!r}, "done") refused: '
                f'{error_code} — {raw}'
            ),
            target_status='done',
        )


class StaleEvidenceRejection(SetTaskStatusRejected):
    """Reopen-freshness gate refused: the done-claim evidence predates a reopen.

    Raised when fused-memory returns ``error == 'done_evidence_stale'`` —
    the found_on_main provenance-integrity gate (task 2674's
    ``_check_reopen_freshness``) detected the writer's evidence commit
    predates the task's most recent ``reopen_at`` stamp. Carries the
    structured fields verbatim (task 2677, PRD
    found-on-main-provenance-integrity §Contract) so callers — the
    orchestrator's provenance-conflict sink — can file a born-at-L2
    escalation without re-parsing the raw rejection string.

    ``done_evidence_stale_override_invalid`` (a malformed
    ``stale_evidence_override``) deliberately stays on the generic
    ``SetTaskStatusRejected`` fallback: the orchestrator's automated
    done-writers never supply an override, so they never encounter it.
    """

    def __init__(
        self,
        task_id: str,
        evidence_commit: str,
        evidence_committed_at: str,
        reopen_at: str,
        agent_id: str,
        raw: str,
    ):
        self.evidence_commit = evidence_commit
        self.evidence_committed_at = evidence_committed_at
        self.reopen_at = reopen_at
        self.agent_id = agent_id
        super().__init__(
            task_id=task_id,
            error_code='done_evidence_stale',
            raw=raw,
            message=(
                f'set_task_status({task_id!r}, "done") refused: '
                f'done_evidence_stale — evidence {evidence_commit!r} '
                f'({evidence_committed_at}) predates reopen_at {reopen_at!r}'
            ),
            target_status='done',
        )


class ExternalResolverError(RuntimeError):
    """Synthesised error: ``get_external_statuses`` returned an unusable result.

    Raised (into the error slot of the ``(statuses, error)`` tuple) in two cases:

    1. **Non-dict / unparseable result** — ``parse_tool_result`` returned an
       error (inner payload was not a dict, JSON parse failure, or no text block).
       The returned statuses dict is ``{}``.

    2. **Partial-result (missing keys)** — the flat statuses dict was present but
       did not contain a key for every requested dep string.  The returned statuses
       dict is the partial dict (not ``{}``) so callers can log what was received,
       but the error flag forces a fail-safe wait (do not silently treat missing
       keys as non-done statuses).

    In both cases ``_external_resolver_failed`` becomes ``True`` via the existing
    ``external_err is not None`` plumbing — no gate-logic changes needed.
    """


# Error-type names that indicate a transient backend failure (taskmaster
# child reconnecting, fused-memory crashed mid-call, network blip).  Matches
# substring so wrapper-formatted strings like ``"TimeoutError(...)"`` and
# ``"asyncio.TimeoutError"`` both classify as transient.
TRANSIENT_ERROR_TYPES = (
    'TimeoutError',
    'ConnectionError',
    'ConnectError',
    'ReadTimeout',
    'WriteTimeout',
    'asyncio.TimeoutError',
)


def _decoded_payload(result: dict) -> Any:
    """The tool's payload: a dict ``structuredContent``, else the JSON of the first text block."""
    structured = result.get('structuredContent')
    if isinstance(structured, dict):
        return structured
    texts = tool_text_blocks(result)
    if not texts:
        return None
    try:
        return json.loads(texts[0])
    except (ValueError, TypeError):
        return None


def _json_rpc_error_payload(error: Mapping) -> dict:
    """The rejection payload standing for a JSON-RPC body's ``error`` object."""
    return {
        'error': EnvelopeShape.JSON_RPC_ERROR.value,
        'hint': f"{error.get('code')}: {error.get('message')}",
    }


def _rejection_payload(response: Any) -> dict | None:
    """The rejection payload of a fused-memory tool reply, or None when the write landed.

    *response* is the whole JSON-RPC body or its CallToolResult, never a bare
    tool payload.
    """
    if not isinstance(response, dict):
        return None
    if isinstance(response.get('error'), Mapping):
        return _json_rpc_error_payload(response['error'])
    result = response.get('result', response)
    if not isinstance(result, dict):
        return None
    payload = _decoded_payload(result)
    if isinstance(payload, dict) and (payload.get('error') or payload.get('success') is False):
        return payload
    error_text = tool_error_text(result)
    if error_text is not None:
        return {'error': EnvelopeShape.IS_ERROR.value, 'hint': error_text}
    return None


def extract_rejection(response: Any) -> str | None:
    """Return a one-line description of a fused-memory rejection, or None on success.

    fused-memory's set_task_status returns structured error dicts (terminal-exit
    gate, phantom-done gate, done_provenance validation) without raising, as the
    reply's ``structuredContent`` or JSON text block. A rejection has either
    ``error`` (truthy) or ``success: False`` in that payload. An ``isError`` reply
    is a rejection even when its text is not JSON, rendered ``IS_ERROR — <prose>``,
    and so is a JSON-RPC error body, rendered ``JSON_RPC_ERROR — <code>: <message>``.
    A no-op (same-status) returns ``success: True, no_op: True`` and is treated
    as success.
    """
    payload = _rejection_payload(response)
    if payload is None:
        return None
    if payload.get('error'):
        hint = payload.get('hint') or payload.get('error_type') or ''
        return f'{payload["error"]}{" — " + hint if hint else ""}'
    return f'success=False payload={payload!r}'


def extract_structured_rejection(response: Any) -> dict | None:
    """Return the structured rejection payload as a dict, or None on success.

    Parallel to :func:`extract_rejection`, but returns the raw payload so
    callers can inspect typed fields (``error``, ``from_status``, …) without
    re-parsing the rendered string. Used by ``set_task_status`` to classify
    ``terminal_exit_rejected`` responses as logical contradictions worthy of
    raising ``TerminalExitRejection``. An ``isError`` reply whose text carries
    no structured error yields ``{'error': 'IS_ERROR', 'hint': <its prose>}``,
    and a JSON-RPC error body ``{'error': 'JSON_RPC_ERROR', 'hint': <code: message>}``.
    """
    return _rejection_payload(response)


def is_transient_rejection(rejection: str | None) -> bool:
    """True when ``rejection`` text names a known transient backend error.

    Used by the ``set_task_status`` retry loop to distinguish recoverable
    backend failures (taskmaster child restarting, fused-memory crashed
    mid-call) from terminal-business rejections (phantom-done gate,
    done_provenance validation, terminal-exit gate).  Transient rejections
    are retried; everything else is surfaced as a warning and returned.
    """
    if not rejection:
        return False
    return any(name in rejection for name in TRANSIENT_ERROR_TYPES)


# LEGACY FALLBACK ONLY as of task 3315 (PRD contract C2).  The PRIMARY
# transient-routing signal is the STRUCTURED ``api_error_status`` field,
# threaded ``TerminalReport -> TaskReport -> Scheduler.record_requeue`` and
# checked first by ``transient_api_error_status`` (INV-1 "structured field
# over regex").  Every 5xx REQUEUED producer now sets that field: γ
# (execute), ι (debugfix), η (review) and θ (planning and simple_task, task
# 3322).  This regex is the defensive fallback for a reason that carries the
# marker without the field, and it is the one and only site that still
# parses the marker.
#
# The marker is composed by ``shared.cli_invoke.classify_agent_failure`` (its
# 5xx rule and its generic ``api_error_status`` rule) and, on the 5xx
# requeue paths, by
# ``orchestrator/src/orchestrator/workflow.py::TaskWorkflow._requeue_on_server_error``.
# A planning failure with a NON-5xx status still writes it into a block
# reason via ``_mark_blocked('Planning failed: ...')``.
_API_ERROR_REASON_RE = re.compile(r'agent API error: HTTP (\d{3})')


def is_transient_api_requeue(
    reason: str | None, *, api_error_status: int | None = None,
) -> bool:
    """True when :func:`transient_api_error_status` resolves a 5xx for this requeue."""
    return transient_api_error_status(reason, api_error_status=api_error_status) is not None


def transient_api_error_status(
    reason: str | None, *, api_error_status: int | None = None,
) -> int | None:
    """The 5xx status that makes a requeue transient, or None when it is not.

    Returns *api_error_status* when it is a 5xx, else the status of the
    ``"agent API error: HTTP <status>"`` marker in *reason* when that is a
    5xx, else None.

    FIELD-FIRST (task 3315, PRD contract C2 / INV-1 "structured field over
    regex"), but POSITIVE-ONLY: EITHER signal suffices and NEITHER can veto
    the other.  Two sources of 5xx evidence:

    1. *api_error_status* — the STRUCTURED status threaded
       ``TerminalReport -> TaskReport -> Scheduler.record_requeue`` from
       ``AgentResult.api_error_status``.  This is the primary signal and
       needs no cooperation from the prose of *reason*: a 5xx here is
       returned before *reason* is even looked at.
    2. The marker in *reason* — retained ONLY as a LEGACY FALLBACK, for a
       reason that carries the marker without the field.  This is the one
       and only site that still parses that marker.

    Source 1 is consulted first, but a ``None`` OR NON-5xx status means only
    "no evidence from the field", never an authoritative None, so it falls
    THROUGH to source 2.  Conflicting evidence (e.g. ``api_error_status=400``
    alongside a ``HTTP 503`` marker in *reason*) therefore returns the
    marker's 503; that disagreement is pinned both ways by
    ``test_non_5xx_field_does_not_veto_legacy_marker`` and
    ``test_5xx_field_wins_without_any_marker``.  The asymmetry is deliberate
    (PRD resolved decision 5): a reason that predates its producer setting
    the field must still route transient.  Producers derive both signals
    from the same ``AgentResult``, so in practice they cannot disagree.

    Both sources classify through ``shared.cli_invoke.is_server_error_status``,
    the single canonical definition of the 5xx band (INV-5) — the band is
    deliberately NOT re-encoded here.  HTTP 4xx (client/auth errors) and
    non-API reasons return None and still count against ``requeue_cap``.

    Note: HTTP 429 (rate-limit / too-many-requests) is intentionally
    classified as non-transient.  Unlike a server-side 5xx overload that
    resolves on its own, a 429 signals a quota or rate-limiting configuration
    problem that benefits from human review.  To change this policy, also
    update the ``test_false_for_non_transient`` parametrize list and the
    PRD's resolved decision 1 (``plans/server-side-api-error-handling-prd.md``).
    """
    if is_server_error_status(api_error_status):
        return api_error_status
    if not reason:
        return None
    m = _API_ERROR_REASON_RE.search(reason)
    if m is None:
        return None
    marker_status = int(m.group(1))
    return marker_status if is_server_error_status(marker_status) else None


# Hard ceiling on the exponent used by `transient_requeue_cooldown` (task 3317
# amend).  `base * 2**(exp - 1)` is a Python int shift with an UNBOUNDED
# exponent, and `float * huge_int` raises `OverflowError: int too large to
# convert to float` past ~1024 bits.  `n` is the task's transient requeue
# count, bounded in practice by `transient_requeue_cap` — but that field is
# validated only `ge=1`, so an operator who raises it into the thousands would
# turn every transient arming into an exception raised out of
# `Scheduler.release`.  Clamping is SEMANTICS-PRESERVING: the envelope is
# already `min(cap_secs, ...)`, and reaching this ceiling would need
# `cap_secs > base_secs * 2**63` (~9.2e18x — a cooldown of ~292 billion years
# at base 1s), which no reachable config can express.
_MAX_BACKOFF_EXPONENT = 64


def transient_requeue_cooldown(
    n: int,
    *,
    base_secs: float,
    cap_secs: float,
    rng: Callable[[float, float], float] | None = None,
) -> tuple[float, float]:
    """Return ``(armed_secs, envelope_secs)`` for the *n*-th transient requeue.

    PRD ``plans/server-side-api-error-handling-prd.md`` contract C3 (task
    3317, resolved decision 7)::

        envelope(n) = min(cap_secs, base_secs * 2**(n - 1))
        armed       = U(envelope / 2, envelope)          # equal jitter

    With the shipped defaults (base 30.0 / cap 900.0) the envelope walks
    30 → 60 → 120 → 240 → 480 → 900 and then stays pinned at the cap.  This
    replaces the flat ``requeue_cooldown_secs`` for requeues classified
    transient by :func:`is_transient_api_requeue` ONLY; a genuine requeue
    keeps the flat cooldown.  Origin incident: the 2026-07-29 provider
    outage, where a flat 30s retry produced 67 starts in one half-hour
    bucket.

    The jitter is EQUAL jitter — the draw floor is ``envelope / 2``, never
    zero — so the arming schedule is monotone-nondecreasing in *n*
    regardless of how the draws land, while still decorrelating a fleet of
    tasks that all began retrying against the same provider at the same
    moment.  *n* is clamped to ``>= 1``, so a degenerate count can only
    degrade toward a full base cooldown, never toward a hot loop.

    Sibling implementation of the same idiom:
    :func:`orchestrator.fm_retry.fm_retry_backoffs`.  The two are
    deliberately NOT merged — this one is single-step and returns its
    envelope for observability (the scheduler stamps it into the state
    snapshot), that one builds a whole budget-spanning schedule and clamps
    its final sleep to the remaining window.

    Args:
        n: The task's transient requeue count at arming (post-increment,
            so the first transient requeue is ``n=1``).
        base_secs: First-step cooldown / exponential base.
        cap_secs: Per-step ceiling; also the answer when ``base > cap``.
        rng: Injectable ``(lo, hi) -> float`` draw, defaulting to
            ``random.uniform``.  Tests inject a boundary function
            (``lambda lo, hi: hi``) for exact assertions — the same seam
            ``fm_retry_backoffs`` exposes.

    Returns:
        ``(armed_secs, envelope_secs)`` — the jittered cooldown to arm, and
        the un-jittered envelope it was drawn from.
    """
    uniform = rng or random.uniform
    # Clamped at BOTH ends: `>= 1` so a degenerate count can only degrade
    # toward a full base cooldown, `<= _MAX_BACKOFF_EXPONENT` so an oversized
    # `transient_requeue_cap` cannot make the shift overflow float (see the
    # constant's comment).  Both bounds are semantics-preserving.
    exp = min(max(1, int(n)), _MAX_BACKOFF_EXPONENT)
    envelope = min(cap_secs, base_secs * (2 ** (exp - 1)))
    return uniform(envelope / 2, envelope), envelope


class RequeueLane(enum.StrEnum):
    """Which retry-cap counter a requeue fed, as ``Scheduler.record_requeue`` decided."""

    GENUINE = 'genuine'
    TRANSIENT = 'transient'
    NON_COUNTING = 'non_counting'


@dataclass(frozen=True)
class RequeueRecord:
    """A single REQUEUED outcome for a task, tracked for the retry cap.

    Instances accumulate in ``Scheduler._requeue_history`` until a DONE
    outcome clears them or the cap is hit and a cap-exhaust escalation is
    submitted.  Fields mirror the cap-exhaust report layout.  ``lane`` and
    ``server_error_status`` are stamped once by ``record_requeue``, so the
    cap-exhaust breakdown reads them rather than re-deriving them.
    """

    attempt: int
    phase: str
    reason: str
    detail: str
    run_id: str
    cost_usd: float
    timestamp: float
    requeue_cause: RequeueCause
    lane: RequeueLane
    server_error_status: int | None

    def __post_init__(self) -> None:
        if self.lane is RequeueLane.TRANSIENT and self.server_error_status is None:
            raise ValueError(
                f'RequeueRecord attempt {self.attempt}: lane TRANSIENT needs the '
                f'5xx server_error_status that routed it, got None',
            )
        if self.lane is RequeueLane.GENUINE and self.server_error_status is not None:
            raise ValueError(
                f'RequeueRecord attempt {self.attempt}: lane GENUINE cannot carry '
                f'server_error_status={self.server_error_status}, which routes TRANSIENT',
            )


@dataclass(frozen=True)
class _ProviderOutage:
    """The provider 5xx requeues in a cap-exhausted history (PRD task θ)."""

    status_counts: tuple[tuple[int, int], ...]
    last_error_detail: str

    @classmethod
    def from_history(cls, history: Sequence[RequeueRecord]) -> _ProviderOutage | None:
        transient = [r for r in history if r.lane is RequeueLane.TRANSIENT]
        if not transient:
            return None
        counts = Counter(
            r.server_error_status for r in transient if r.server_error_status is not None
        )
        return cls(tuple(counts.most_common()), transient[-1].detail)

    def distribution(self) -> str:
        """Most frequent first, e.g. ``'HTTP 529 x7, HTTP 503 x3'``."""
        return ', '.join(f'HTTP {status} x{count}' for status, count in self.status_counts)

    def event_statuses(self) -> dict[str, int]:
        return {str(status): count for status, count in self.status_counts}

    def last_error_tail(self) -> str:
        return self.last_error_detail[-500:]


@dataclass(frozen=True)
class SchedulerCallbacks:
    """Constructor-injected Harness→Scheduler callback bundle (task 2235).

    Replaces nine post-construction ``scheduler._on_*``-style monkey-patches
    with a single immutable bundle passed to ``Scheduler.__init__``.  Every
    field defaults to ``None`` so a bare ``Scheduler(config)`` (no
    ``callbacks=`` argument) collapses to an all-no-op bundle — the existing
    bare-Scheduler unit-test contract is unaffected.  Frozen: the Harness
    builds one bundle at construction time; there is no post-hoc mutation or
    half-wired window.

    ``on_starvation_warn(task_id, *, summary, detail, level=0)`` files the
    watchdog's escalation at *level*: 0 for the pinning gates' info trail, 1
    for a ``park_blocked`` firing, which only a human or the holder can clear.

    ``allowance_reserve_refusal(work_class)`` is the usage gate's answer to
    "would a caller of this class be refused now" (task 10431); a task it
    refuses is not started (:meth:`Scheduler.reserve_hold`).
    """

    on_park_stop_trip: Callable[[str, PauseClass], Any] | None = None
    on_external_dep_block: Callable[..., Any] | None = None
    on_delivered_check_block: Callable[..., Any] | None = None
    on_starvation_warn: Callable[..., Any] | None = None
    on_starvation_resolve: Callable[..., Any] | None = None
    warm_base_health_probe: Callable[..., Any] | None = None
    on_warm_base_warn: Callable[..., Any] | None = None
    on_warm_base_promote_l2: Callable[..., Any] | None = None
    on_warm_base_resolve: Callable[..., Any] | None = None
    suppress_blocked_write: Callable[[str], bool] | None = None
    read_already_landed_tick_view: Callable[[], Awaitable[AlreadyLandedTickView]] | None = None
    read_pending_escalations_by_task: (
        Callable[[], Awaitable[PendingEscalationsByTask | None]] | None
    ) = None
    allowance_reserve_refusal: ReserveRefusalQuery | None = None


_ConsultSnapshotT = TypeVar('_ConsultSnapshotT')


async def _read_consult_snapshot(
    reader: Callable[[], Awaitable[_ConsultSnapshotT]] | None, *, what: str,
) -> _ConsultSnapshotT | None:
    """One per-consult read for the already-landed gate; ``None`` when absent or failed.

    ``None`` sends the gate back to that read per candidate, so a failure here
    costs latency, never a verdict, and can NEVER abort the tick (PROPERTY 1).
    """
    if reader is None:
        return None
    try:
        return await reader()
    except Exception:
        logger.warning(
            'Already-landed consult: reading the %s raised — failing open (the '
            'gate does its own per-candidate reads this tick, PROPERTY 1)',
            what,
            exc_info=True,
        )
        return None


def _render_retry_cap_report(
    *,
    task_id: str,
    run_id: str,
    cap: int,
    history: list[RequeueRecord],
    cost_usd: float,
    outage: _ProviderOutage | None,
) -> str:
    """Render the markdown report artifact for a retry-cap exhaustion event.

    Progressive-disclosure layout: header with totals, per-attempt timeline,
    then a documented SQL query for digging deeper into the event_store.
    """
    exhausted_at = datetime.now(UTC).isoformat()
    lines = [
        f'# Retry Cap Exhausted: task {task_id}',
        '',
        f'- **Run ID:** {run_id}',
        f'- **Cap:** {cap}',
        f'- **Attempts recorded:** {len(history)}',
        f'- **Cost-to-date (this run):** ${cost_usd:.2f}',
        f'- **Exhausted at:** {exhausted_at}',
    ]
    if outage is not None:
        lines.append(f'- **Provider outage:** {outage.distribution()}')
    lines.extend(['', '## Timeline', ''])
    if not history:
        lines.append('_No attempts recorded._')
        lines.append('')
    for record in history:
        iso = datetime.fromtimestamp(record.timestamp, UTC).isoformat()
        status = (
            f' (HTTP {record.server_error_status})'
            if record.server_error_status is not None else ''
        )
        lines.extend([
            f'### Attempt {record.attempt} — phase={record.phase} at {iso}',
            '- **Outcome:** REQUEUED',
            f'- **Lane:** {record.lane.value}{status}',
            f'- **Block reason:** {record.reason}',
            f'- **Block detail:** {record.detail[:500]}',
            f'- **Cost (this attempt):** ${record.cost_usd:.2f}',
            '',
        ])
    lines.extend([
        '## Dig deeper',
        '',
        f'Full phase/outcome stream for task `{task_id}` in run `{run_id}`:',
        '',
        '```sql',
        '-- Run from the project root:',
        'sqlite3 data/orchestrator/runs.db \\',
        "  \"SELECT timestamp, event_type, phase, role, data \\",
        "   FROM events \\",
        f"   WHERE task_id='{task_id}' AND run_id='{run_id}' \\",
        '   ORDER BY timestamp\"',
        '```',
        '',
    ])
    return '\n'.join(lines)


def _build_delivered_check_escalation(
    *,
    task_id: str,
    dep_id: str,
    dep_status: str,
    check: dict,
    main_sha: str,
) -> tuple[str, str]:
    """Render the PRD Resolved-6 summary/detail pair for a delivered-check
    grace-streak escalation (task 2583, epsilon).

    ``check`` is the FAILED check's full descriptor, as authored in the
    dep's ``metadata.delivered_checks`` — looked up by name at the call
    site (:meth:`Scheduler._compute_delivered_check_cache`) rather than
    passed in from delta's minimal per-tick ``fail_detail_by_dep`` shape,
    so the escalation can name the pattern/script/args/paths/expect that
    delta's dispatch-gate cache does not persist. The per-kind subject
    field comes from ``shared.capability_manifest.CHECK_SUBJECT_FIELD``,
    so a new check kind never renders a field its descriptor lacks.

    Renders the failure only. The check's owner, declaration sites, remedy and
    re-pend line are appended at filing time by
    ``orchestrator/delivered_check_owner.py::render_check_owner``.

    Pure rendering — no side effects, no scheduler state.
    """
    name = check.get('name')
    kind = check.get('kind')
    sha12 = main_sha[:12]
    summary = (
        f'DEP_CAPABILITY_NOT_DELIVERED: task {task_id} — dep {dep_id} '
        f'{dep_status} but check {name!r} fails on main@{sha12}'
    )
    lines = [
        f'Delivered check {name!r} (kind={kind}) failed against main@{sha12}.',
        f'Dependency: task {dep_id} (status={dep_status}).',
    ]
    # Name the field the descriptor ACTUALLY has. The former grep/script
    # binary emitted a bare `pattern: None` for any third kind, into a body
    # that routes straight to a human.
    subject_field = CHECK_SUBJECT_FIELD.get(kind or '', 'pattern')
    if subject_field != 'paths':
        # kind='path' is its own subject, and `paths:` is already emitted
        # unconditionally below — printing it twice would be its own defect.
        lines.append(f'{subject_field}: {check.get(subject_field)}')
    if kind == 'script':
        lines.append(f'args: {check.get("args", [])}')
    lines.append(f'paths: {check.get("paths", [])}')
    lines.append(f'expect: {check.get("expect")}')
    lines.append('observed: FAILED')
    detail = '\n'.join(lines)
    return summary, detail


def _delivered_checks_descriptor_digest(checks: list | None) -> str:
    """Canonical-JSON sha256 hex digest of a dep's whole ``delivered_checks``
    list (task 2975).

    :meth:`Scheduler._compute_delivered_check_cache` folds this digest into
    its persistent cache key alongside ``(dep_task_id, main_sha)`` so that
    an operator correcting a check descriptor (pattern/paths/script/args)
    at a FIXED main SHA is a cache MISS — forcing a re-evaluation on the
    very next sweep — rather than continuing to serve a stale cached
    verdict until an unrelated commit advances main and prunes it
    (esc-2911-1/2 recurrence).

    ``sort_keys=True`` canonicalizes dict-key order within each check so a
    cosmetic key reordering does not needlessly bust the cache; list order
    is deliberately preserved (order determines which check is reported
    first on failure). ``checks or []`` normalizes both ``None`` and ``[]``
    to the same digest — mirroring the falsy-checks short-circuit already
    used at the collection site. Pure function: no scheduler state, no
    side effects. Mirrors the repo's pure-hashlib sha256 hexdigest
    convention (``agents/write_set.py``, ``shared/task_metadata.py``).
    """
    return hashlib.sha256(
        json.dumps(checks or [], sort_keys=True, separators=(',', ':'), default=str).encode(
            'utf-8'
        )
    ).hexdigest()


def _terminal_record_is_immutable(record: dict) -> bool:
    """Whether a fetched TERMINAL dep record can be served from the cross-tick cache.

    A record carrying ``metadata.delivered_checks`` may have its descriptor
    corrected in place, and a scheduled self-deploy's ``deploy_state.phase``
    advances after it goes done; both must be re-fetched.
    """
    metadata = record.get('metadata') or {}
    return declared_checks(metadata).is_empty and not awaits_scheduled_restart(metadata)


class McpSessionLike(Protocol):
    """Structural interface for MCP session objects.

    Both ``McpSession`` (production) and ``_StubMcpSession`` (eval mode)
    conform to this interface.  Typing the optional *mcp_session* kwarg on
    ``Scheduler.__init__`` against this Protocol lets pyright verify that any
    injected stub actually provides the expected API — a mis-shaped stub will
    be caught at type-check time rather than at runtime.
    """

    async def call_tool(
        self,
        name: str,
        arguments: dict,
        *,
        timeout: float = ...,
    ) -> dict: ...


@runtime_checkable
class SchedulerFacade(Protocol):
    """Structural interface for the task-store back-channel a ``TaskWorkflow``
    needs from its ``scheduler`` -- task-status/data operations, NOT the
    liveness/callback surface described by ``SchedulerCallbacks`` above.

    Both ``Scheduler`` (production) and the lightweight ``FakeScheduler`` test
    double (``orchestrator/tests/_workflow_helpers.py``) conform structurally
    to this Protocol without either inheriting from the other. Relocated here
    from ``workflow._SchedulerLike`` (task 2235) so the Scheduler owns the
    seam it describes, rather than the seam being declared privately by its
    consumer. ``@runtime_checkable`` additionally lets tests assert
    conformance with ``isinstance()`` at runtime -- on top of (not instead
    of) the ``TYPE_CHECKING`` pyright-only conformance blocks in
    test_workflow_e2e.py / test_workflow_dry_run_hook.py /
    _workflow_helpers.py that pin the exact method shapes.
    """

    async def set_task_status(
        self,
        task_id: str,
        status: str,
        /,
        *,
        done_provenance: dict | None = ...,
        reopen_reason: str | None = ...,
        claimant_run_id: str | None = ...,
        heartbeat_at: str | None = ...,
    ) -> None: ...
    async def set_task_claimant(
        self,
        task_id: str,
        /,
        *,
        claimant_run_id: str | None = ...,
        heartbeat_at: str | None = ...,
    ) -> None: ...
    async def mark_done(
        self,
        task_id: str,
        /,
        *,
        kind: str,
        sha: str,
        note: str | None = ...,
    ) -> None: ...
    async def handle_blast_radius_expansion(
        self,
        task_id: str,
        current: list[str],
        needed: list[str],
        /,
        *,
        persist_files: list[str] | None = ...,
    ) -> BlastRadiusResult: ...
    async def acquire_uncontested(
        self, task_id: str, modules: list[str], /, *, reason: str,
    ) -> UncontestedAcquisition: ...
    async def get_status(self, task_id: str, /) -> str | None: ...
    async def get_task(self, task_id: str, /) -> dict | None: ...
    async def update_task(
        self, task_id: str, metadata: str | dict, *, append: bool = ...,
    ) -> bool: ...
    async def dispatch_tool(
        self, name: str, arguments: dict, *, timeout: float = ...,
    ) -> dict: ...
    async def submit_task(
        self, arguments: dict, *, timeout: float = ...,
    ) -> SubmitOutcome: ...
    async def get_tasks(self, *, statuses: Iterable[str] | None = ...) -> list[dict]: ...
    async def get_statuses(
        self, ids: list[str] | None = ...,
    ) -> tuple[dict[str, str], Exception | None]: ...
    async def tasks_by_train(self, train_id: str, /) -> list[dict]: ...
    def clear_requeue_count(self, task_id: str, /) -> None: ...
    def note_merge_phase_entered(self, tid: str, /) -> None: ...
    def clear_merge_phase(self, tid: str, /) -> None: ...
    def blocked_writes_suppressed(self, task_id: str, /) -> bool: ...


@dataclass
class TaskAssignment:
    """A task that has been assigned to a workflow slot, with module locks held."""

    task_id: str
    task: dict
    modules: list[str]


@dataclass(frozen=True)
class BlastRadiusResult:
    """Outcome of ``Scheduler.handle_blast_radius_expansion``.

    Three legal shapes:

    - ``applied``: the locks now cover the refined scope;
    - not ``applied``, no ``repend_error``: metadata.files persisted, the row
      re-pended, and the locks released;
    - not ``applied``, with ``repend_error``: the pending write died, and the
      locks are deliberately still held.
    """

    applied: bool
    repend_error: Exception | None = None

    def __post_init__(self) -> None:
        if self.applied and self.repend_error is not None:
            raise ValueError(
                'an applied refinement writes no pending row, so it cannot '
                f'carry a re-pend error: {self.repend_error!r}'
            )


@dataclass(frozen=True)
class PsiHold:
    """One tick's dispatch-admission hold, fixed when ``_phase_psi_gate`` decided it.

    ``metric`` is the tripping arm's config field (D10 rank) and ``floor`` the
    ``min_inflight_floor`` that ``in_flight`` met. Both come from the config the
    gate read, so a hot reload that lands later in the tick (``apply_reload``
    mutates ``config.psi_admission`` in place) cannot change what the
    ``dispatch_deferred`` event reports.
    """

    metric: str
    sample: PsiSample
    in_flight: int
    floor: int


@dataclass
class TickContext:
    """Per-tick mutable state threaded through ``acquire_next``'s phase list.

    Built once per tick (after the pre-ctx preamble in ``acquire_next`` —
    guards, ``get_tasks``, empty-tasks drain, status/id index build, and
    ``AgeAnchors.observe``) and passed to each ``_phase_*`` method in
    ``Scheduler._TICK_PHASE_ORDER`` order. Fields are the six task-named
    fields (``tasks``, ``status_map``, ``tasks_by_id``, ``external_cache``,
    ``overrides``, ``candidates``) plus every other piece of per-tick state a
    phase reads or writes.

    Deliberately a MUTABLE dataclass, not frozen: phases mutate shared
    per-tick state in place exactly as the pre-decomposition inline locals
    did (``status_map`` backfilled, ``candidates`` filtered, ``external_cache``
    / ``psi_hold`` written across phases). Co-located here (not a new module)
    to avoid a circular import — it references ``OverrideRow``, ``PsiHold``,
    and ``TaskAssignment``, all already defined/imported in this module.

    ``terminal_dep_records`` (task 2692, δ/ε follow-up): holds fetched
    TERMINAL (done/cancelled) dep records that are referenced by a pending
    task but absent from ``tasks_by_id`` — the active-only ``get_tasks``
    fetch that seeds ``tasks_by_id`` excludes done/cancelled producers, so
    a just-completed dep carrying ``metadata.delivered_checks`` would
    otherwise be invisible to the delivered-check gate. Populated by
    ``_phase_backfill_terminal_dep_records`` (via the lean per-id
    ``get_task`` primitive) and consulted ONLY by the delivered-check and
    scheduled-deploy arms of ``dependency_verdict.py::deps_verdict`` and by
    ``_compute_delivered_check_cache``, as a purely additive fallback when
    ``tasks_by_id.get(dep_id)`` is ``None`` — NEVER merged into
    ``tasks_by_id`` itself, since ~20 other phases (``_phase_stale_sweep``,
    ``_phase_park_gc``, ...) assume ``tasks_by_id`` holds only active tasks.
    ``deferred_terminal_deps`` names the deps that phase's fetch budget
    deferred before their record was ever cached, so the scheduled-deploy
    arm waits on them rather than failing open.

    ``dropped_at_confirmation`` names the claimed winners this tick's store
    re-read refused (:meth:`Scheduler._confirm_claim`), so a later phase does
    not claim and re-read a row already known to be stale.

    ``tasks_read_at`` is the wall-clock instant just before this tick's
    ``get_tasks`` read, which the claimant heartbeats in ``tasks`` are judged
    as of; it is None only for a context no tick read built.

    ``reserve_holds`` names, by task id, the tasks the allowance reserve held
    back this tick (:meth:`Scheduler._dispatch_eligibility`). Only dispatch is
    held: the landed consults still see them (:meth:`landed_consult_tasks`).
    """

    tasks: list[dict]
    status_map: dict[str, str]
    tasks_by_id: dict[str, dict]
    max_id: int = 0
    external_cache: dict[str, str] = field(default_factory=dict)
    external_resolver_failed: bool = False
    delivered_check_cache: dict[str, bool] | None = field(default_factory=dict)
    terminal_dep_records: dict[str, dict] = field(default_factory=dict)
    deferred_terminal_deps: frozenset[str] = frozenset()
    overrides: dict[str, OverrideRow] = field(default_factory=dict)
    overrides_for_diff: dict[str, OverrideRow] = field(default_factory=dict)
    effective_priorities: dict[str, str] = field(default_factory=dict)
    transitive_counts: dict[str, int] = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)
    candidate_signals: dict[str, str | None] = field(default_factory=dict)
    gated_ids: set[str] = field(default_factory=set)
    stale_ids: set[str] = field(default_factory=set)
    psi_hold: PsiHold | None = None
    dispatch_deferred_emitted: bool = False
    scope: DispatchScope = DispatchScope.ANY
    dropped_at_confirmation: set[str] = field(default_factory=set)
    tasks_read_at: datetime | None = None
    reserve_holds: dict[str, ReserveHold] = field(default_factory=dict)

    def tier_of(self, task_id: str, task: dict) -> str:
        """*task_id*'s tier this tick: its effective priority, else its own ``priority`` coerced."""
        return self.effective_priorities.get(task_id, coerce_tier(task.get('priority')))

    def landed_consult_tasks(self) -> list[dict]:
        """The tasks the landed consults ask about: the candidates, then the tasks the reserve held."""
        held = [self.tasks_by_id[tid] for tid in self.reserve_holds if tid in self.tasks_by_id]
        return [*self.candidates, *held]

    def reserve_holds_not_landed(self) -> dict[str, ReserveHold]:
        """This tick's reserve holds, less any task a landed consult is driving to done instead."""
        return {tid: hold for tid, hold in self.reserve_holds.items() if tid not in self.gated_ids}


# Sentinel a `_phase_*` method returns to mean "proceed to the next phase in
# `Scheduler._TICK_PHASE_ORDER`".  A bare `TaskAssignment | None` return
# can't distinguish "this phase is done, keep going" from a genuine terminal
# `TickOutcome(assignment=None)` (idle tick) since `None` is itself a valid
# terminal value — this sentinel disambiguates continue-vs-terminate.
_CONTINUE = object()


@dataclass(frozen=True)
class TickOutcome:
    """Terminal result returned by a `_phase_*` method to END the tick.

    ``assignment`` is exactly what ``acquire_next`` should return this tick
    — a ``TaskAssignment`` on a successful dispatch, or ``None`` for an idle
    tick (no candidates, lock conflicts, PSI hold with no eligible dispatch).
    """

    assignment: TaskAssignment | None


@dataclass(frozen=True)
class DispatchEligibility:
    """Whether a task is a dispatch candidate, its cooldown signal, and the reserve hold that alone refused it."""

    eligible: bool
    signal: str | None
    reserve_hold: ReserveHold | None = None


@dataclass(frozen=True)
class _PinCandidate:
    """One pinned task that passed the pin queue's static filters this tick.

    ``tier`` is its effective priority, ``signal`` the dispatch-cooldown
    signal :meth:`Scheduler._eligible_for_dispatch` returned with it.
    """

    task_id: str
    task: dict
    pin_order: int
    tier: str
    signal: str | None


@dataclass(frozen=True)
class _ConfirmedClaim:
    """A claimed winner the store confirmed: its current row and its dispatch-cooldown signal."""

    task: dict
    signal: str | None


class _DispatchRefusal(enum.Enum):
    """Why a claimed winner is not dispatched after all: the store dropped it, or could not be read."""

    NO_LONGER_DISPATCHABLE = 'no_longer_dispatchable'
    UNREADABLE = 'unreadable'


@dataclass(frozen=True)
class _BackfillGrant:
    """The facts behind one EASY-backfill admission (task 3823 / PRD C7).

    Carries the PREDICTION and the BOUND it was compared against, not just the
    verdict.  Settlement at release re-reads both to decide whether a hold
    overstayed, and the ``park_backfill_granted`` /``park_backfill_overstay``
    payloads are built straight from these fields — so nobody has to
    reconstruct the arithmetic from log lines to answer "why was this
    admitted, and did it hold up?" (INV-2).

    ``granted_at`` is wall POSIX seconds stamped at DISPATCH, not at
    admission: :meth:`Scheduler._backfill_admission` is a pure decision that
    ``try_acquire`` may still refuse (INV-3), and a grant that never became a
    dispatch must not contribute a realized duration.  It is therefore ``0.0``
    on a freshly-decided grant and filled in by ``_record_backfill_grant``.
    """

    task_id: str
    modules: tuple[str, ...]
    park_owners: tuple[str, ...]
    predicted_hold: float
    safety_factor: float
    admission_bound: float
    provable_assembly_delay: float
    granted_at: float = 0.0


@dataclass
class _BackfillScanCache:
    """Per-scan memo for backfill admission's READ-ONLY inputs (task 3823).

    ``_backfill_admission`` runs for every scored candidate whose first
    ``try_acquire`` fails, on every tick, and ``_provable_assembly_delay``
    rebuilds the whole park map and re-medians every blocking holder's
    remaining time each time it is called.  Between the loop's awaits nothing
    it reads is mutated — ``clear_parks_for`` and ``_bump_skip_and_maybe_park``
    are on the dispatch path, which returns, or run after the loop — so every
    candidate in that stretch re-derives an identical answer.  The loop's one
    await that resumes the scan is the confirmation of a winner the store then
    drops (:meth:`Scheduler._confirm_claim`): a release or a concurrent pass
    can move holds and parks during it, so the scan replaces its memo there.

    Scoped to ONE scan and nulled in a ``finally``, not kept on the Scheduler:
    park and hold state genuinely does move between ticks, and a memo that
    outlived its scan would hand a later tick a stale gap.  Existence of the
    cache is what enables memoization at all, so a call made outside a scan
    (a direct unit-test call, a future caller) is computed exactly.
    """

    parks: dict[str, dict] | None = None
    delays: dict[str, float] = field(default_factory=dict)


def _iter_pending_deps_in(
    tasks: list[dict], dep_set: Iterable[str]
) -> Iterator[tuple[str, str]]:
    """Yield ``(task_id, dep_id)`` for each pending task's dep found in *dep_set*.

    Shared iteration shape for the three near-identical local dep-backfill
    passes in ``Scheduler.acquire_next`` (degraded-bump, recovered-clear,
    still-missing-bump) — they differ only in which dep-id collection they
    test membership against and what they do with the matched pair, so the
    task/dep walk itself is factored out here.
    """
    for t in tasks:
        tid = str(t.get('id', ''))
        if t.get('status') != 'pending' or not tid:
            continue
        for d in t.get('dependencies') or []:
            dep_id = str(d.get('id', d) if isinstance(d, dict) else d)
            if dep_id in dep_set:
                yield tid, dep_id


def train_order_key(task: Mapping[str, Any]) -> tuple[int, int]:
    """A declared-train member's place in its train, root to tip: ascending
    ``metadata.train.order``, with a missing or non-integer order last.  A
    train's tip is the last member in this order."""
    train = (task.get('metadata') or {}).get('train') or {}
    order = train.get('order') if isinstance(train, dict) else None
    if order is None:
        return (1, 0)
    try:
        return (0, int(order))
    except (TypeError, ValueError):
        return (1, 0)


def _reject_contradictory_metadata_mode(
    metadata_mode: str | None, append: bool
) -> None:
    """Raise if a metadata write asks for both 'merge' and additive semantics.

    THE single definition of the contradictory-pair rejection (task 3890),
    shared by ``Scheduler.update_task`` and by the ``FakeMetadataBackend`` test
    double in ``orchestrator/tests/_workflow_helpers.py``.  It lives at module
    scope, and the fake calls THIS function rather than restating the
    condition, so the double cannot drift back into being more permissive than
    production: a later narrowing or widening of the rule lands in both callers
    at once, by construction.  (Test-infrastructure-lies-about-production drift
    is the exact failure class this guard was added to close, so re-opening it
    by hand-copying the condition would be self-defeating.)

    The check has to live client-side, not be delegated downwards: because
    ``append`` is deliberately never forwarded on the wire by
    ``Scheduler.update_task`` (``append=False`` would resolve to a destructive
    REPLACE on the backend), the pair can never reach the backend's
    ``sqlite_task_backend.py::_resolve_metadata_mode``, so without this every
    orchestrator caller would be permanently exempt from any backend-side
    rejection of it.  Task 3581 is the sibling backend fix for the same
    contradiction one layer down, and it HAS landed — but that does not make
    this one redundant belt-and-braces: because ``append`` never reaches the
    wire, 3581's guard is structurally unreachable from any orchestrator
    caller.  Exactly one guard fires per path — this one for orchestrator
    callers, 3581's for direct-MCP callers (interactive / curator / recon) —
    so removing either would leave its path unguarded.

    Deliberately exactly one cell wide: ``('replace', True)`` (the sanctioned
    destructive co-signal) and ``('additive', True)`` (both signals agree) stay
    honored, and ``('merge', append=False/omitted)`` — the default-safe #4271
    path — is untouched.  The *append* test is truthiness, NOT ``is True``,
    deliberately: the mode resolver it guards reads ``'additive' if append``,
    so an identity check would let a truthy non-bool (``append=1`` from a
    dict-splat or a JSON-derived flag) slip past the guard while still reading
    as additive intent to the resolver — resolving to 'merge' and forwarding
    the very clobber this rejects.  Truthiness preserves the same one-cell
    narrowness, since ``append=False``/omitted is falsy either way.

    Raises
    ------
    ValueError
        If ``metadata_mode='merge'`` is passed alongside a truthy ``append``.
    """
    if metadata_mode == 'merge' and append:
        raise ValueError(
            "Refusing a contradictory metadata_mode='merge' + append=True "
            'update_task call: append=True asks for the ADDITIVE recursive '
            "union merge while metadata_mode='merge' asks for a SHALLOW "
            'last-write-wins overwrite, and there is no coherent way to do '
            "both.  Resolving it silently to 'merge' overwrote nested keys "
            "wholesale — a task's whole memory_hints blob (authored "
            'entities/queries and all) replaced by the incoming stub '
            'instead of unioned with it.  State intent explicitly: pass '
            "metadata_mode='additive' (or append=True alone) to UNION "
            'nested list/dict fields into the existing blob, or drop '
            "append=True and keep metadata_mode='merge' to CONFIRM a "
            'shallow top-level last-write-wins overwrite.'
        )


def _park_records(parks_by_owner: Mapping[str, Mapping[str, Any]]) -> dict[str, ParkRecord]:
    return {owner: ParkRecord.model_validate(rec) for owner, rec in parks_by_owner.items()}


def _fallback_modules(task_id: str) -> list[str]:
    """The lock key of a task whose files derive none: one generic key named for the task."""
    return [f'task-{task_id or "unknown"}']


def _psi_degradations(sample: PsiSample, cfg: PsiAdmissionConfig) -> dict[str, str]:
    """Map each degraded load component whose loss disables a LIVE gate arm
    to the operator-facing description of that loss.

    Host PSI always counts: an unreadable host sample makes every arm inert
    this tick (DA-D6 fail-open). The runqueue and own-cgroup components count
    only while their arm is on, because a degraded component behind an off arm
    costs the gate nothing (PRD plans/load-throttle-harmonisation-prd.md D2).
    """
    degraded: dict[str, str] = {}
    if not sample.read_ok:
        degraded['host_psi'] = (
            'host PSI /proc/pressure: failing open, heavy dispatch is NOT throttled'
        )
    if cfg.runqueue_ratio is not None and not sample.runqueue_read_ok:
        degraded['runqueue'] = '/proc/stat runqueue: runqueue_ratio arm inert'
    if cfg.own_cpu_some_avg10 is not None and not sample.own_read_ok:
        own_cgroup = sample.own_cgroup or '(unresolved)'
        degraded['own_cgroup'] = f'own cgroup {own_cgroup}: own_cpu_some_avg10 arm inert'
    return degraded


def _describe_records_flipped_past(rows: Sequence[Escalation]) -> str:
    """Name the open records a stranded-blocked flip went past; the caller
    has already decided that none of them pins."""
    if not rows:
        return 'no open escalation'
    return 'open escalation(s) that do not pin: ' + ', '.join(
        f'{e.id} (severity={e.severity}, level={e.level}, category={e.category})'
        for e in rows
    )


class Scheduler:
    """Selects next eligible task and manages module locks."""

    # Ordering-as-data (task 2236, W10-β): the SINGLE source of dispatch
    # order for acquire_next's per-tick phase sequence. acquire_next
    # iterates this tuple directly (`for label in self._TICK_PHASE_ORDER`)
    # to invoke each `_phase_<label>` method, so reordering/editing this
    # literal changes real dispatch order — it is not documentation.
    # Asserted by test_tick_phase_order_literal and
    # test_acquire_next_delegates_to_phase_list in
    # tests/test_scheduler_tick_phases.py.
    _TICK_PHASE_ORDER: tuple[str, ...] = (
        'backfill_dep_status',
        'backfill_terminal_dep_records',
        'stale_sweep',
        'cooldown_gc',
        'redispatch_stranded_blocked',
        'external_dep_policy',
        'delivered_check_gate',
        'drain_park_eviction',
        'park_gc',
        'stamp_milestone',
        'override_snapshot_gc',
        'compute_priorities',
        'reserve_now',
        'override_diff',
        'build_candidates',
        'landed_outbox_gate',
        'already_landed_gate',
        'starvation',
        'empty_candidate_gate',
        'psi_gate',
        'select_pins',
        'select_timed_gates',
        'select_scored',
    )

    # Synthetic task_id keying the fm-read-storm escalation's has_open_l1
    # dedup (task 2704, survey finding C3) — mirrors
    # Harness._SCHEDULER_PAUSE_SENTINEL ('__scheduler__').
    _FM_READ_STORM_SENTINEL: str = '__fm_read_storm__'

    def __init__(
        self,
        config: OrchestratorConfig,
        event_store: EventStore | None = None,
        *,
        callbacks: SchedulerCallbacks | None = None,
        mcp_session: McpSessionLike | None = None,
        time_source: Callable[[], float] | None = None,
        override_store: OverrideStore | None = None,
        monotonic_clock_source: Callable[[], float] | None = None,
        park_eviction_store: ParkEvictionRequestStore | None = None,
        wall_time_source: Callable[[], datetime] | None = None,
        state_snapshot_path: Path | None = None,
        jitter_source: Callable[[float, float], float] | None = None,
        branch_work_reader: Callable[[], Mapping[str, BranchWork]] | None = None,
        eligibility_clock_store: EligibilityClockStore | None = None,
        pause_policy_lookup: Callable[[PauseClass], PausePolicy] | None = None,
        is_task_id: Callable[[str], bool] | None = None,
    ):
        self.config = config
        # Constructor-injected Harness callback bundle (task 2235).  Omitting
        # callbacks= collapses to an all-None SchedulerCallbacks so bare-
        # Scheduler unit tests are unaffected.
        self._callbacks: SchedulerCallbacks = callbacks or SchedulerCallbacks()
        self._time_source: Callable[[], float] = resolve_monotonic_time_source(time_source)
        # Wall-clock source (task 2335 β) for the milestone time-gate: unlike
        # self._time_source (monotonic, resets across restarts), milestone
        # anchors/deadlines are persisted wall-clock timestamps that must
        # compare correctly after a process restart. Injectable so tests can
        # drive deterministic dated/delayed milestone scenarios.
        self._wall_now: Callable[[], datetime] = resolve_wall_time_source(wall_time_source)
        # Jitter draw for the transient-requeue backoff (task 3317 / PRD C3).
        # NOT a clock: a ``(lo, hi) -> float`` uniform draw, the same seam
        # ``fm_retry_backoffs``'s ``rng`` parameter exposes, so deterministic
        # tests can inject a boundary function (``lambda lo, hi: hi``) and
        # assert exact armed cooldowns instead of sampling a random band.
        # Production leaves it None and gets ``random.uniform``.
        self._jitter_source: Callable[[float, float], float] = (
            jitter_source if jitter_source is not None else random.uniform
        )
        # Injectable so a test can drive a halt the policy refuses (PRD §6
        # invariant 1) without patching the module table.
        self._pause_policy_lookup: Callable[[PauseClass], PausePolicy] = (
            pause_policy_lookup if pause_policy_lookup is not None else policy_for
        )
        # The ids the backing task store can name; any other id is answered locally.
        self._is_task_id: Callable[[str], bool] = (
            is_task_id if is_task_id is not None else looks_like_task_id
        )
        # Monotonic clock source for the park-stop rolling-window transition
        # recorder.  time.monotonic avoids false-trip / stale-entry artefacts
        # from non-monotonic wall-clock skew (NTP steps, VM clock drift).
        # Injectable via the ``monotonic_clock_source`` kwarg so deterministic
        # tests can inject a fixed lambda without touching production semantics.
        # NOTE: callers MUST inject a monotonic-style source (no epoch relation,
        # immune to NTP/clock skew).  Injecting ``time.time`` will break trip
        # semantics under clock adjustments.
        self._park_stop_clock: Callable[[], float] = resolve_monotonic_time_source(
            monotonic_clock_source
        )
        # Only the injectable WALL clock is passed down (task 3823 / PRD task
        # η), so park install stamps share one epoch with _emit_lock_event's
        # timestamps and with the ISO strings in the event log.  Without it,
        # park_age_secs() would be measuring
        # `Scheduler._wall_now() - <some other clock>`.
        self.lock_table = ModuleLockTable(config, wall_time_source=self._wall_now)
        self.event_store = event_store
        # Module hold-duration predictor (task 3822 / PRD task ζ).  Built
        # unconditionally, BEFORE any event store exists: the Harness
        # constructs the Scheduler with event_store=None and attribute-injects
        # the store later (harness.py:1498-1514 -> :2121-2122), so the live
        # feed needs somewhere to go from the first tick.  The durable seed
        # happens in finish_startup(), by which time the store is attached.
        #
        # The sample floor is read from config HERE AND NOWHERE ELSE (task 3823
        # / PRD task η).  hold_history.py deliberately stands alone without the
        # config object and so carries only a module default (:591-593), which
        # makes this construction site the single seam where the
        # ``backfill_min_samples`` leaf becomes live — hard-coding it would
        # leave an operator's edit silently inert.
        #
        # It is passed as a PROVIDER, not a value, because the leaf is declared
        # green-tier (config.py:5045): ``apply_reload`` writes the new floor
        # into this same config object in place, and a value captured here
        # would be frozen for the process era — reload_config would report the
        # leaf applied while the predictor kept certifying from the old floor.
        # A pull (resolved inside each ``predicted_hold``) matches the house
        # contract every other reloadable consumer honours — ``_backfill_admission``
        # reads ``self.config.X`` at call time — so no reload hook has to exist;
        # a push would have to be re-issued at every entry point and
        # ``HoldHistory.predicted_remaining`` calls ``predicted_hold``
        # INTERNALLY, so a push discipline would silently miss that path.  The
        # lambda closes over ``self``, not ``self.config``, so a wholesale
        # config replacement is picked up too, not merely an in-place leaf write.
        #
        # ``window`` and ``stale_open_secs`` stay at their module defaults on
        # purpose: C7 names only the sample floor, and adding unrequested knobs
        # widens the config surface for no contract.
        self._hold_history = HoldHistory(
            min_samples=lambda: self.config.backfill_min_samples
        )
        # EASY-backfill grant bookkeeping (task 3823 / PRD C7).  One entry per
        # live back-filled dispatch, popped at release when the realized hold
        # is judged against the bound admission promised.
        self._backfill_grants: dict[str, _BackfillGrant] = {}
        # The overstay RATE is measured over a bounded window of the most
        # recent SETTLEMENTS — one bool appended per settled grant, True on a
        # breach.  Deliberately not lifetime totals: see
        # _BACKFILL_OUTCOME_WINDOW for why a never-decaying ratio re-files an
        # L1 the operator has already acted on.
        #
        # Settlements, not grants, are the denominator: only a settled grant
        # has a realized hold to judge, so a live one contributes nothing in
        # either direction (a grants denominator would count it while it could
        # not yet contribute a breach, understating the rate), and a grant
        # evicted by the _BACKFILL_GRANTS_MAX backstop — which can never settle
        # — is simply never sampled instead of sitting in a denominator forever.
        self._backfill_outcomes: deque[bool] = deque(maxlen=_BACKFILL_OUTCOME_WINDOW)
        # The factor the current window was accumulated under.  A retune is a
        # new policy era, so the sample from the old one is discarded rather
        # than left to keep the rate above threshold after the fix.
        self._backfill_outcomes_factor = float(config.backfill_safety_factor)
        # Set for the duration of ONE scored dispatch scan and nulled after —
        # None means "not in a scan, compute exactly".  See _BackfillScanCache.
        self._backfill_scan_cache: _BackfillScanCache | None = None
        self._mcp_session = mcp_session
        self._dispatched: set[str] = set()
        # The live early-start claim of each dependent, from its claim until release(dependent).
        self._early_start_claims: dict[str, EarlyStartClaim] = {}
        # Tasks whose locks are a hold restore_hold took and no dispatch has
        # superseded since; _claim and release end the mark, so it never returns.
        self._restored_holds: set[str] = set()
        # Task 2408 mechanism 2: attribute-injected by the Harness right
        # after it constructs its EscalationQueue (harness.py, mirroring the
        # review_checkpoint.escalation_queue injection one line above that
        # site) — the Scheduler is built long before the queue exists, so
        # constructor injection is impossible.  None (the default, and the
        # value in every test that doesn't set it) is a fail-safe: the
        # blocked-redispatch sweep (_phase_redispatch_stranded_blocked) can
        # never verify "no open escalation" without it, so it never flips.
        self.escalation_queue: EscalationQueue | None = None
        # --- Structured recovery-disposition emission (task 3535) ---
        # Emission CADENCE state for _phase_redispatch_stranded_blocked's veto
        # sites.  This phase runs per dispatch TICK, so an unconditional emit
        # would append one event row per tick per pinned task indefinitely;
        # the tracker gates on the veto SIGNATURE changing instead.  Both are
        # also read getattr-tolerantly at their use sites, since bare-Scheduler
        # unit tests build minimal instances (the same accommodation
        # escalation_queue-is-None carries above).
        self._recovery_veto_tracker = RecoveryVetoStreakTracker()
        #: One-shot latch for the PROCESS-scoped queue-absent notice; re-armed
        #: by the phase whenever the queue is present.
        self._recovery_queue_absent_emitted = False
        # --- Workflow-cancel grace stamp (task 2235, relocated from Harness) ---
        # Written by cancel_workflow/hard_cancel_workflow so a mid-run
        # reconcile sweep does not race a workflow's finally-block teardown
        # (park→deferred / restart→pending) for _RECONCILE_CANCEL_GRACE_S
        # seconds after cancellation.  Lives beside _dispatched/lock_table
        # (their single writer = the Scheduler).  Semantics mirror the
        # harness's former _workflow_cancel_recent exactly.
        self._workflow_cancel_at: dict[str, float] = {}
        self._RECONCILE_CANCEL_GRACE_S: float = 30.0
        # --- Pre-enqueue MERGE-phase grace stamp (task 2753) ---
        # Written by TaskWorkflow.note_merge_phase_entered on entry to
        # ``_run_merge_phase`` (Phase-1 rebase + scoped re-verify), cleared at
        # the durable-enqueue boundary (clear_merge_phase, after
        # register_and_enqueue_merge_request) and defensively in the harness's
        # slot-exit finally.  Read by the orchestrator self-redeploy
        # coordinator's precondition/force-fire hold via merge_phase_grace_active
        # so a pre-enqueue merge workflow — invisible to the merge-queue-depth
        # check — is not cancelled by a redeploy before it reaches the durable
        # journal.  Per-task monotonic stamp (not a bare set) so a hung verify
        # auto-expires and can never veto the redeploy forever.  Mirrors the
        # _workflow_cancel_at idiom above.
        self._merge_phase_at: dict[str, float] = {}
        self._memory_url = config.fused_memory.url
        self._project_root = str(config.project_root)
        # Starvation watchdog inputs (tasks 3821, 9636), all durable in the
        # eligibility clock's file: the eligibility age, and the watchdog state
        # (lock refusals, announced tasks, the cap cohort and its last
        # announcement, each task's latest watchdog pin, task 12331), whose
        # pin-history upgrade is dated on this scheduler's wall clock.
        self._eligibility = EligibilityClock(eligibility_clock_store, self._project_root)
        self._watchdog_state = WatchdogState.load_from(
            None if eligibility_clock_store is None else eligibility_clock_store.db_path,
            self._project_root,
            now=self._wall_now,
        )
        # The continuity probe's one git child (task 3820, PRD C3); git.* is
        # restart-only, so binding the branch names at construction is correct.
        self._branch_work_reader: Callable[[], Mapping[str, BranchWork]] = branch_work_reader or partial(
            read_branch_work,
            Path(self._project_root),
            main_branch=config.git.main_branch,
            branch_prefix=config.git.branch_prefix,
        )
        self._module_cache: dict[str, list[str]] = {}  # task_id -> expanded modules
        self._fallback_warned: set[str] = set()  # task IDs already warned about fallback
        self._requeue_until: dict[str, float] = {}  # task_id -> monotonic deadline
        # ADDITIVE sibling of _requeue_until (task 3317 / PRD contract C3):
        # per-task cooldown facts for the state snapshot's `requeue_cooldowns`
        # key.  _requeue_until itself keeps its plain dict[str, float] shape —
        # the two eligibility readers, the per-tick GC sweep and several tests
        # all depend on that — so the operator-facing detail lives here rather
        # than widening the deadline map's value type.
        #
        # Holds ONLY values FIXED AT ARMING.  Nothing may be derived from
        # "now": _build_snapshot_payload content-dedups the snapshot to
        # throttle disk writes, so a field recomputed per tick (a naive
        # `remaining_secs`) would make every payload byte-different and defeat
        # the throttle.  Written by `_arm_requeue_cooldown` (from `release`);
        # popped in lockstep by `_gc_expired_cooldowns` so an entry can never
        # outlive its deadline, and EARLIER by `clear_requeue_count` when the
        # task reaches a terminal outcome and is no longer waiting to retry.
        self._requeue_cooldown_meta: dict[str, RequeueCooldown] = {}
        # Per-task dispatch timestamps (monotonic) for the dispatch-cooldown
        # gate.  Set immediately after a successful dispatch; cleared when the
        # task transitions to a terminal status.  Process-local — an
        # orchestrator restart is an acceptable implicit reset (reconciliation
        # re-marks tasks needing the gate).
        self._last_dispatch_at: dict[str, float] = {}  # task_id -> monotonic ts
        # Per-task retry-cap tracking.  Count of REQUEUED outcomes since the
        # last DONE (or cap-exhaust); history is the per-attempt record used
        # by the cap-exhaust escalation report.  Both are process-local — an
        # orchestrator restart is an acceptable implicit reset.
        self._requeue_counts: dict[str, int] = {}
        self._transient_requeue_counts: dict[str, int] = {}
        self._requeue_history: dict[str, list[RequeueRecord]] = {}
        # task_id -> the POST-INCREMENT transient requeue count of a requeue
        # whose cooldown has not been armed yet (task 3317 / PRD contract C3,
        # open question 1).  Written by ``record_requeue``'s transient route
        # (route 2) and CONSUMED — popped unconditionally — by ``release``,
        # which is its sole reader.
        #
        # WHY THE CUMULATIVE COUNTER ALONE IS INSUFFICIENT.
        # ``record_requeue`` runs strictly before ``release`` for the same
        # outcome (``Harness._run_slot``'s finally block calls
        # ``_apply_retry_cap`` and then ``scheduler.release``), so
        # ``_transient_requeue_counts[task_id]`` is already post-increment at
        # arming time — but it is CUMULATIVE and cannot say whether THIS
        # requeue was transient.  A task carrying 2 prior transient requeues
        # that then requeues GENUINELY would read 2 and wrongly arm a 60s
        # backoff, violating boundary row 4's "genuine requeue stays flat
        # 30s".  The stamp supplies both halves at once: the ``n`` for the
        # envelope AND the transient-vs-genuine discrimination.
        #
        # It is consume-once precisely so a stamp can never leak into a later
        # flat arming: ``release`` pops it even when ``requeued=False`` (the
        # cap-exhaust shape), and ``clear_requeue_count`` drops it alongside
        # the counters.
        self._pending_transient_cooldown: dict[str, int] = {}
        # --- Fairness state (see orchestrator.config.FairnessConfig) ---
        self._skip_count: dict[str, int] = {}  # task_id -> consecutive top-skip count
        # Per-pin pin_blocked cadence (task 6040): a pin's blocked episode
        # ends when it dispatches or leaves the pin queue.
        self._pin_blocked = PinBlockedLimiter()
        # Per-candidate park_refused cadence (task 6328): an episode ends on a
        # dispatch, a refusal by anything else, or leaving candidacy.
        self._park_refusals = ParkRefusalEpisodes()
        # Per-tier cap bookkeeping: remember the effective priority of every
        # currently-dispatched task so acquire_next can count slots at-or-below
        # a candidate's tier without re-walking the full task graph.
        self._dispatched_priority: dict[str, str] = {}
        # The legacy score's age anchors (age_anchors.py).
        self.age_anchors = AgeAnchors(self._project_root)
        # Test-injectable override for the _write_snapshot_best_effort write
        # target (task 2418), and so for the construction-time read of the
        # last-written tiers just below.  None (default) preserves current behavior: the
        # path is derived from _project_root and the no-project-root guard
        # applies.  When set, the write goes to this exact path instead —
        # bypassing both the derivation and the guard, since an explicit path
        # is always honored — decoupling the on-disk write target from
        # _project_root, which some tests must also use as an OverrideStore
        # lookup key.  Mirrors the _read_psi_sample-style constructor-vs-
        # instance-attr seam pattern used elsewhere in this class.
        self._state_snapshot_path: Path | None = state_snapshot_path
        # Effective-priority cache: seeded from the last-written snapshot, then
        # replaced at the end of each acquire_next tick so get_state_snapshot()
        # can include it without re-fetching tasks.
        self._last_effective_priorities: dict[str, str] = last_written_tiers(self._snapshot_path())
        # --- Priority-override state ---
        self._override_store: OverrideStore | None = override_store
        self._lookup_pins = LookupPins(
            lambda: self._override_store, self._project_root, clock=self._time_source,
        )
        # Public alias for shutdown-path callers (harness checkpoint) — read-only.
        self.override_store: OverrideStore | None = override_store
        # Snapshot from the previous tick, used to diff-detect override changes
        # and emit the priority_override_* / task_pinned / pin_queue_reordered events.
        self._prev_overrides_snapshot: dict[str, OverrideRow] = {}
        # Whether the snapshot has been seeded from the store on the first tick.
        # On scheduler restart, pre-existing overrides must NOT fire spurious
        # priority_override_set / task_pinned events — they represent state that
        # was already known, not fresh user actions.  The first tick seeds the
        # snapshot without emitting events; subsequent ticks diff-emit normally.
        self._overrides_initialized: bool = False
        # --- Park-eviction store (task 1871) ---
        self._park_eviction_store: ParkEvictionRequestStore | None = park_eviction_store
        # Consecutive fm-read-failure streak (task 2704, survey finding C3).
        # A plain scheduler-global int, NOT a StreakCounter/StreakRegistry
        # entry: the failure is scheduler-wide (the whole task read failed),
        # not per-task-id, and the registry GCs by task-id — a plain int
        # reset-on-success cannot leak. Bumped by _note_fm_read_failure,
        # zeroed by _reset_fm_read_failure_streak on any successful read.
        self._fm_read_failure_streak: int = 0
        # The I-6 arming gate and its storm-escape state (task 3819, PRD D12).
        self._anchor_gate = AnchorCoverageGate()
        # The continuity work-product probe (task 3820, PRD C3).  The lambdas
        # read self at call time, so a hot TTL retune and the late
        # attribute-injected escalation_queue are both honoured.
        self.work_product = WorkProductProbe(
            ttl_secs=lambda: self.config.scoring.continuity_probe_ttl_secs,
            clock=self._time_source,
            escalate=lambda l1: file_sentinel_l1(self.escalation_queue, l1),
            resolve=lambda sentinel, resolution: resolve_sentinel_l1(self.escalation_queue, sentinel, resolution),
        )
        # --- Startup gate (task 2235, W10-α) ---
        # False until finish_startup() is called.  acquire_next() asserts
        # this — a runtime check for the "startup reconcile sweeps run
        # before the first dispatch tick" invariant (previously comment-only).
        self._started: bool = False
        # --- Park-and-stop pause state (task 1322) ---
        self._paused: bool = False
        self._pause_reason: str | None = None
        self._pause_class: PauseClass | None = None
        # Rolling deque of (task_id, monotonic_timestamp) pairs for each
        # successful blocked transition.  Entries older than
        # park_stop_parked_window_hours * 3600s are lazily evicted on each
        # _record_blocked_transition() call.  Storing task_id alongside the
        # timestamp enables per-task de-duplication: idempotent re-sets
        # (blocked→blocked, e.g. from a recovery loop or post-restart replay)
        # count as ONE transition per task within the window rather than N.
        self._blocked_transitions: deque[tuple[str, float]] = deque()
        # Companion set for O(1) de-dup lookup: contains the task_ids of all
        # entries currently in _blocked_transitions.  Kept in sync with the
        # deque — entries are added/removed together.
        self._blocked_task_ids_in_window: set[str] = set()
        # --- Consecutive-tick streak counters (task 2124) ---
        # Backed by StreakCounter/StreakRegistry (orchestrator.streaks).  The
        # registry owns COUNTING + GC only; fire/escalate/block decisions stay
        # at the call sites below, which keep reading thresholds fresh from
        # self.config each tick (hot-reload-safe).  The legacy dict/set
        # attributes further down are ALIASED to each counter's backing
        # container (same object, never rebound — see StreakCounter.gc's
        # docstring) so every existing call site and test that reads/writes
        # them directly keeps working unchanged.
        self._streak_external_unresolved = StreakCounter(key_fn=lambda k: k[0])
        self._streak_local_backfill = StreakCounter(key_fn=lambda k: k[0])
        self._streak_hold = StreakCounter()
        self._streak_resolver_degraded = StreakCounter()
        self._streak_starvation = StreakCounter()
        # Delivered-check dep-gate hold-visibility streak (task 2580, delta
        # of the capability-delivered-checks PRD). Dedicated counter — kept
        # separate from _streak_hold (the external-dep gate's own hold
        # streak) so the two gates' visibility never collide/reset each
        # other. Bumped by _note_delivered_hold on every tick a dependent is
        # withheld by a cached-False (ran-and-FAILED) delivered check.
        self._streak_delivered_hold = StreakCounter()
        # Per-(dependent_task_id, dep_task_id) count of CONSECUTIVE
        # ran-and-FAILED sweep ticks (task 2583, epsilon). Distinct from
        # _streak_delivered_hold (which is keyed by dependent only, and
        # covers ANY checked dep): this counter is keyed per (dependent,
        # dep) pair so two dependents sharing the same failing dep escalate
        # independently. Bumped only on a ran-and-FAILED tick — NEVER on
        # errored/absent (delta's fail-safe contract, PRD row 7). Cleared
        # (a) once it crosses delivered_checks.grace_cycles and fires the
        # born-at-L2 escalation (clear-then-fire — lets a persistent
        # failure re-escalate after a resolve), or (b) on an all-DELIVERED
        # tick for that dependent (streak-reset-on-pass).
        self._streak_delivered_fail = StreakCounter(key_fn=lambda k: k[0])
        # Persistent per-(dep_task_id, main_sha, descriptor_digest)
        # delivered-check result cache (task 2580, delta; descriptor-digest
        # dimension added task 2975). Keyed by the SHA the check was
        # evaluated against so a new commit on main naturally self-heals:
        # stale entries for the previous SHA are pruned by
        # _compute_delivered_check_cache once it observes main has moved,
        # forcing a fresh re-evaluation rather than trusting a result that
        # predates the capability landing. ALSO keyed by
        # _delivered_checks_descriptor_digest(checks) — a canonical-JSON
        # sha256 of the dep's whole metadata.delivered_checks list — so an
        # operator correcting a check descriptor (pattern/paths/script) at
        # a FIXED main SHA lands on a different key than a prior sweep's
        # cached entry: the edit is a cache MISS, forcing re-evaluation on
        # the very next sweep instead of continuing to serve a verdict
        # computed against the old descriptor until main happens to advance
        # (esc-2911-1/2). Each sweep also prunes any sibling digest-variant
        # entries left for the SAME (dep_task_id, main_sha) by an earlier
        # descriptor, bounding growth to one variant per (dep, sha) instead
        # of accumulating one entry per historical edit. Process-local — an
        # orchestrator restart is an
        # acceptable implicit reset (mirrors every other process-local
        # cache above). Only ever holds DELIVERED=True entries (REFILE of
        # task 2782/2783): True is monotone-safe at a fixed tree (a
        # capability present at a SHA stays present), but FAILED is not
        # monotone-safe against the OBSERVATION — a transient git-grep miss
        # at the same SHA must not wedge the gate — so FAILED is
        # deliberately never written here and is re-run every sweep (see
        # the FAILED branch below).
        self._delivered_check_cache: dict[tuple[str, str, str], bool] = {}
        # The main SHA the cache above was last pruned/keyed against. None
        # before the first sweep that finds at least one checked dep.
        self._delivered_check_sha: str | None = None
        # Per-dep_task_id count of CONSECUTIVE sweeps where at least one of
        # its checks resolved ERRORED (and none FAILED) — i.e. the dep was
        # left uncached this sweep (reviewer_comprehensive amendment).
        # Diagnostic-only: bounds the WARNING log at
        # _DELIVERED_CHECK_ERROR_LOG_THRESHOLD so a persistently-misconfigured
        # check (bad regex/path, missing/non-executable script) is
        # observable in logs even though row 7 deliberately withholds the
        # delivered_check_gate_held EVENT/streak for errored (that stays a
        # pure fail-safe wait — no dispatch-gate visibility spam). Popped
        # once the dep resolves definitively (DELIVERED/FAILED cached) so a
        # later, unrelated error episode starts its own count from zero.
        self._delivered_check_error_streak: dict[str, int] = {}
        # Cross-tick cache of fetched TERMINAL dep records, keyed by
        # dep_id (task 2692, reviewer_comprehensive performance amendment).
        # Populated by _phase_backfill_terminal_dep_records and consulted
        # there BEFORE issuing any get_task call: a terminal (done/
        # cancelled) task's record with NO metadata.delivered_checks is
        # treated as immutable once observed, so a dep_id already present
        # here is served for free on every later tick instead of being
        # re-fetched — without this, a mature project's every pending task
        # would re-fetch every one of its completed local deps on EVERY
        # tick forever, even though the common case is a dep with no
        # metadata.delivered_checks at all.
        # Never evicted (process-local — an orchestrator restart is an
        # acceptable implicit reset, matching every other process-local
        # cache above). A cached record that DOES carry
        # metadata.delivered_checks is re-validated (re-fetched and the
        # cache entry refreshed) on every sweep instead of served stale
        # (task 2977) — otherwise an operator correcting a DONE dep's
        # check descriptor in place, at a fixed main SHA, would be served
        # the stale descriptor forever, freezing task 2975's descriptor-
        # digest self-heal. The remaining accepted, rare staleness
        # trade-off is narrower: adding delivered_checks to a previously-
        # checkless, already-warmed record is not observed until an
        # orchestrator restart resets the cache.
        self._terminal_dep_record_cache: dict[str, dict] = {}
        self._streak_registry = StreakRegistry()
        self._streak_registry.register('external_unresolved', self._streak_external_unresolved)
        self._streak_registry.register('local_backfill', self._streak_local_backfill)
        self._streak_registry.register('hold', self._streak_hold)
        self._streak_registry.register('resolver_degraded', self._streak_resolver_degraded)
        self._streak_registry.register('delivered_hold', self._streak_delivered_hold)
        self._streak_registry.register('delivered_fail', self._streak_delivered_fail)
        self._streak_registry.register(
            'starvation', self._streak_starvation, on_gc=self._starvation_gc_resolve
        )
        # Cause-change-reset counter backing the malformed-milestone log dedup
        # (task 2335 β amendment: reviewer_comprehensive observability
        # finding).  Keyed by task_id; touch(cause=<malformed signature>) is
        # called from _milestone_time_gated's fail-safe branches so a
        # permanently-broken metadata.milestone warns once instead of every
        # tick/candidate-loop forever.  GC'd for free by the existing
        # per-tick _streak_registry sweep like every other streak counter.
        self._streak_milestone_malformed = StreakCounter()
        self._streak_registry.register('milestone_malformed', self._streak_milestone_malformed)
        # Consecutive park-install attempts that left a module blocked
        # (task 5308); rate-limits reservation_install_blocked.
        self._streak_park_install_blocked = StreakCounter()
        self._streak_registry.register(
            'park_install_blocked', self._streak_park_install_blocked
        )

        # Per-(task_id, dep_string) count of consecutive ticks where the dep
        # resolved to a sentinel (unknown_project/unknown_task/malformed).
        # Process-local — a scheduler restart is an acceptable implicit reset,
        # matching _requeue_counts/_skip_count idioms above.
        # ALIASED to _streak_external_unresolved.counts (task 2124).
        self._external_unresolved_counts = self._streak_external_unresolved.counts
        # Per-(task_id, dep_id) count of consecutive ticks where the LOCAL dep
        # backfill get_statuses call degraded (parse failure or empty result).
        # Mirrors _external_unresolved_counts for local deps.  GC'd in the
        # per-tick stale-id sweep alongside _external_unresolved_counts.
        # ALIASED to _streak_local_backfill.counts (task 2124).
        self._local_backfill_unresolved_counts = self._streak_local_backfill.counts
        # Per-task_id count of consecutive ticks where the external-dep gate
        # held dispatch (either because the resolver was degraded, or because
        # all deps returned live non-done statuses).  Keyed by task_id (str).
        # Process-local — same rationale as _external_unresolved_counts.
        # GC'd alongside _external_unresolved_counts in the per-tick stale-id sweep.
        # ALIASED to _streak_hold.counts (task 2124).
        self._external_hold_streak = self._streak_hold.counts
        # Tracks the most-recent cause for _external_hold_streak[task_id].
        # Reset alongside the streak.  When the cause changes tick-over-tick
        # (e.g. resolver degraded → dep live) the streak resets to zero so the
        # emitted external_dep_gate_held.cause always reflects the dominant
        # (consecutive-run) reason, not a mixed accumulation.
        # ALIASED to _streak_hold.causes (task 2124).
        self._external_hold_cause = self._streak_hold.causes
        # Per-task_id count of CONSECUTIVE ticks where the resolver was degraded
        # (external_err is not None).  Keyed by task_id (str) — whole-tick
        # granularity (the resolver fails for every dep on a tick, so per-dep
        # keying is unnecessary).  At threshold, the task is escalated via
        # _on_external_dep_block(category='infra_issue') so a PERMANENT
        # resolver/parse/transport failure reaches a human instead of waiting
        # silently forever (prefer-loud backstop, task 1855).
        # Process-local; GC'd in the per-tick stale-id sweep alongside
        # _external_hold_streak / _external_hold_cause.
        # ALIASED to _streak_resolver_degraded.counts (task 2124).
        self._external_resolver_degraded_counts = self._streak_resolver_degraded.counts
        # --- Starvation watchdog state (tasks 1880, 3821, 9636, 12331) ---
        # The eligibility age lives in self._eligibility and the lock
        # refusals, announced tasks, cap cohort and each task's latest
        # watchdog pin record in self._watchdog_state, all durable; the streak
        # counter holds the escalated set, seeded from the durable announced
        # set so a restart re-announces nothing.  Cleared when the task
        # dispatches or is GC'd.
        # ALIASED to _streak_starvation.escalated (task 2124).
        self._starvation_escalated = self._streak_starvation.escalated
        for tid in self._watchdog_state.announced():
            self._streak_starvation.mark_escalated(tid)
        # Whether the escalated set has been seeded from the open watchdog
        # escalations a previous process filed (task 3821).
        self._starvation_rehydrated = False
        # The cap report the queue last reflected; the cap L1 is re-synced
        # only when the report changes (a failed sync retries next tick).
        self._last_cap_report: CapReport | None = None
        # --- Warm-base hard-down watchdog state (task 2061) ---
        # SINGLETON latch — one host-scoped warm-lane CoW seed base, so exactly
        # one signal/window/L2 (unlike the starvation watchdog's per-task dict/
        # set above).  True while the base is a definite ABSENT; also HALTS
        # acquire_next (mirrors the _paused park-stop short-circuit) so no
        # task is dispatched into a base that cannot seed it.
        self._warm_base_hard_down: bool = False
        # Wall-clock timestamp (from _time_source) the latch was engaged —
        # the anchor for the l2_window_secs bounded-remediation window.  None
        # while not latched.
        self._warm_base_hard_down_since: float | None = None
        # Whether the single born-at-L2 escalation has already been promoted
        # for the CURRENT latch engagement.  Reset to False whenever the latch
        # re-engages after a resolve.
        self._warm_base_l2_promoted: bool = False
        # Injected async hook installed by the Harness — the landed-outbox
        # consult-before-dispatch gate (task 2156, W1 δ — PRD
        # merge-queue-reliability §8.2 SD-1, boundary B5).  Signature:
        # (task_id: str) -> bool (async).  True means the task's merge has
        # already landed on main (advanced_sha is an ancestor) and it is
        # being driven to done inline by the hook's own shared
        # reconcile-to-done routine, so acquire_next() must NOT dispatch it
        # this tick.  Default None so bare-Scheduler unit tests are
        # unaffected and the gate is a no-op until the Harness wires it up.
        self._landed_outbox_gate: Callable[[str], Any] | None = None
        # Injected PSI reader for the dispatch-admission gate (task 2328,
        # DA3 of PRD docs/prds/dispatch-admission-load-cap.md).  Defaults to
        # the real reader with this project's id bound here, so the
        # own-cgroup reading resolves df-<project_id>.slice (task 3590); tests
        # reassign ``scheduler._read_psi_sample = lambda: PsiSample(...)`` —
        # mirrors the ``_landed_outbox_gate`` seam above (instance attr, no
        # new constructor kwarg).  Signature: () -> PsiSample.
        self._read_psi_sample: Callable[[], PsiSample] = partial(
            read_psi_sample, project_id=config.fused_memory.project_id
        )
        # The store re-read of a claimed dispatch winner (task 11430):
        # conftest's _hermetic_dispatch_row patches the module-level name
        # before construction, exactly as it does read_psi_sample above.
        self._refresh_dispatch_row: Callable[[dict], Awaitable[FreshRow | TaskAbsent | TaskReadFailed]] = partial(
            refresh_dispatch_row, self
        )
        # Rate-limit timestamps (monotonic, via self._time_source) for the
        # dispatch-admission gate's WARNING streams — deliberately
        # separate so "PSI unreadable" (fail-open, DA-D6) and "deferring
        # heavy dispatch" (throttle, DA-D2) cannot rate-limit each other into
        # silence, and kept per degraded component for the same reason.
        self._last_dispatch_deferred_log: float = 0.0
        self._psi_degradation_logged_at: dict[str, float] = {}
        # Injected async hook installed by the Harness — the already-landed
        # pre-dispatch gate (task 2313), architecturally parallel to
        # _landed_outbox_gate above but sourced from live git state (ancestry
        # / merge-marker / content-equivalence) rather than this
        # orchestrator's own merge queue, so it also catches OUT-OF-BAND
        # landings (sibling direct-merge, prior run, squash/rebase/manual).
        # Signature: AlreadyLandedGate (async). True means the task is
        # already fully landed on main and has been driven to done inline by
        # the hook's own routine, so acquire_next() must NOT dispatch it this
        # tick. Default None so bare-Scheduler unit tests are unaffected.
        self._already_landed_gate: AlreadyLandedGate | None = None
        # --- Snapshot write throttle (task 1332) ---
        # Monotonic timestamp of the last successful _write_snapshot_best_effort
        # disk write.  None before the first write; the first write always
        # proceeds regardless of the throttle interval.
        self._last_snapshot_write_ts: float | None = None
        # Serialised payload from the last disk write.  Used for content-diff:
        # if the new payload is byte-identical, the disk write is skipped even
        # after the time gate passes (populated in step-6; kept here for
        # structural completeness and future use).
        self._last_snapshot_payload: str | None = None
        # Serialises concurrent _write_snapshot_best_effort invocations so that
        # tick writes and flush writes never race on the shared .json.tmp path.
        self._snapshot_write_lock: asyncio.Lock = asyncio.Lock()
        # One-time dedup flag for the project_root guard warning so it logs at
        # most once per scheduler instance, not every tick.
        self._snapshot_guard_warned: bool = False
        # One-time dedup flag for override-store read failures: a broken store
        # is a static deployment condition, so one traceback per instance is
        # enough — callers are time-throttled by _write_snapshot_best_effort.
        self._override_store_warned: bool = False
        # The last tick's allowance-reserve holds (task 10431): set on every
        # tick, None on entry and whenever the tick held nothing.
        self._last_tick_reserve_hold: ReserveHoldTick | None = None

    @property
    def callbacks(self) -> SchedulerCallbacks:
        """The immutable Harness callback bundle this scheduler was built with."""
        return self._callbacks

    @property
    def last_tick_reserve_hold(self) -> ReserveHoldTick | None:
        """The tasks the allowance reserve held back in the last :meth:`acquire_next` tick, or None."""
        return self._last_tick_reserve_hold

    # --- Park-and-stop pause API (task 1322) ---

    @property
    def is_paused(self) -> bool:
        """True when the scheduler is paused and acquire_next() returns None."""
        return self._paused

    @property
    def pause_reason(self) -> str | None:
        """Human-readable reason for the current pause, or None if not paused."""
        return self._pause_reason

    @property
    def pause_class(self) -> PauseClass | None:
        """The class of the current pause, or None if not paused."""
        return self._pause_class

    @property
    def parked_live_count(self) -> int:
        """Count of task_ids currently in the park-stop sliding window (de-duped).

        Equal to len(_blocked_task_ids_in_window).  Exposed as a public property
        so the digest subsystem (and any other observer) does not need to access
        the private set directly.  Task 1327 encapsulation.
        """
        return len(self._blocked_task_ids_in_window)

    @property
    def parked_window_churn_count(self) -> int:
        """Count of (task_id, timestamp) entries in the park-stop rolling deque.

        Equal to len(_blocked_transitions).  Counts raw transitions in the window
        (may exceed parked_live_count if the deque has not been evicted yet).
        Exposed as a public property for the digest subsystem.  Task 1327.
        """
        return len(self._blocked_transitions)

    def pause(self, reason: str, pause_class: PauseClass) -> None:
        """Pause the scheduler.  acquire_next() will return None until resume().

        Every halt passes through here, so this is where a class whose policy
        forbids halting is refused (PRD §6 invariant 1).

        Idempotent: if already paused, the original reason and class are kept
        and a DEBUG log is emitted.  The pause state is in-memory only; callers
        that need persistence (e.g. Harness.pause_scheduler) must persist
        separately.

        Raises:
            HaltNotPermittedError: *pause_class* may not halt.
        """
        self._pause_policy_lookup(pause_class).require_may_halt()
        if self._paused:
            logger.debug(
                'Scheduler.pause() called while already paused '
                '(existing reason=%r class=%s, new reason=%r class=%s) '
                '— keeping original',
                self._pause_reason, self._pause_class, reason, pause_class,
            )
            return
        self._paused = True
        self._pause_reason = reason
        self._pause_class = pause_class
        logger.info('Scheduler paused (%s): %s', pause_class, reason)

    def resume(self) -> None:
        """Resume the scheduler.  Next acquire_next() tick will dispatch normally.

        Idempotent: if not paused, this is a no-op.

        Clears the rolling ``_blocked_transitions`` deque so the operator's
        resume establishes a clean baseline.  Without this, a still-full deque
        (the window is a monotonic-clock 1h by default) would cause the next
        blocked transition — e.g. an in-flight workflow finishing shortly after
        resume — to immediately re-trip the park-stop pause, silently undoing
        the operator's action.  Requiring fresh transitions post-resume keeps the
        circuit breaker observable: trips correspond to bursts after resume,
        not stale history from before it.
        """
        if not self._paused:
            logger.debug('Scheduler.resume() called while not paused — no-op')
            return
        self._paused = False
        self._pause_reason = None
        self._pause_class = None
        self._blocked_transitions.clear()
        self._blocked_task_ids_in_window.clear()
        logger.info('Scheduler resumed')

    def _maybe_fire_park_stop_trip(self) -> None:
        """Check if the park-stop trip threshold is met and fire the callback.

        Guards (checked in order, earliest exit first):
          1. Already paused — no re-trip.
          2. park_stop_enabled=False — trip suppressed (but deque still records).
          3. Callback not wired — no-op.
          4. Count < threshold — not yet.

        When all guards pass, this method:
          a. SYNCHRONOUSLY calls self.pause(reason, PauseClass.PARK_STOP) —
             the latch step.  This immediately sets _paused=True so any
             concurrent coroutine that has
             already appended its timestamp but hasn't yet called
             _maybe_fire_park_stop_trip will see _paused=True and return at
             guard 1 without scheduling a duplicate callback.  This prevents the
             race where N concurrent set_task_status('blocked') calls each
             observe _paused=False (the async callback hasn't run yet) and each
             schedule their own ensure_future — resulting in N-threshold+1
             duplicate callbacks and an equal number of duplicate
             run_store.save_scheduler_pause / scheduler_paused event writes.
          b. Formats a human-readable reason string and logs a WARNING.
          c. Schedules the full callback (harness.pause_scheduler) via
             asyncio.ensure_future() — fire-and-forget so the status write is
             never delayed.  The callback receives (reason,
             PauseClass.PARK_STOP); its own scheduler.pause call becomes a no-op because _paused is already True (idempotent).
             Persistence (run_store) and event emission still fire exactly once.

        The synchronous latch is the key invariant: pause() BEFORE ensure_future.

        Crash semantics — at-most-once on disk: the in-memory ``_paused`` latch
        is set synchronously, but the ``run_store.save_scheduler_pause`` write
        and ``scheduler_paused`` event emission both live inside the scheduled
        ``harness.pause_scheduler`` coroutine.  If the orchestrator crashes
        (or the loop is shut down) AFTER the latch is set but BEFORE that
        coroutine executes, the pause is observable in-memory and in the WARN
        log but never reaches disk.  The next restart will therefore NOT
        restore the pause — operators investigating a near-trip crash should
        verify ``run_store.load_scheduler_pause`` reflects the expected state
        before resuming dispatch.  This trade-off is intentional: keeping the
        status write off the synchronous path avoids blocking the caller
        (set_task_status) on a SQLite write.
        """
        if self._paused:
            return
        if not self.config.park_stop_enabled:
            return
        if self._callbacks.on_park_stop_trip is None:
            return
        n = len(self._blocked_transitions)
        threshold = self.config.park_stop_parked_threshold
        if n < threshold:
            return
        window_hours = self.config.park_stop_parked_window_hours
        reason = (
            f'park-stop: {n} tasks transitioned to blocked within '
            f'{window_hours}h (threshold={threshold})'
        )
        # SYNCHRONOUS LATCH: set _paused=True immediately so concurrent
        # coroutines see the paused state before the async callback runs.
        # This must happen before asyncio.ensure_future to close the race
        # window between "trip detected" and "callback sets _paused".
        self.pause(reason, PauseClass.PARK_STOP)
        logger.warning('Park-stop trip: %s — pausing scheduler', reason)
        try:
            t = asyncio.ensure_future(
                self._callbacks.on_park_stop_trip(reason, PauseClass.PARK_STOP)
            )
            # Attach a done-callback so exceptions inside harness.pause_scheduler
            # (e.g. RunStore write failure, EventStore emit failure) are logged
            # immediately rather than surfacing as GC-collected Task warnings
            # with no context.  Without this the operator sees the scheduler is
            # paused but has no diagnostic for why persistence failed.
            t.add_done_callback(
                lambda f: logger.error(
                    'park-stop trip callback raised an exception',
                    exc_info=f.exception(),
                )
                if not f.cancelled() and f.exception() is not None
                else None
            )
        except RuntimeError:
            # No running event loop — should not happen in production since
            # set_task_status is always called from an async context.  Log and
            # skip rather than crashing the caller.
            logger.warning(
                'park-stop trip: no running event loop; callback not scheduled'
            )

    def _record_blocked_transition(self, task_id: str) -> None:
        """Record a successful blocked transition in the rolling deque.

        De-duplicates by *task_id*: if the same task is already counted within
        the rolling window (e.g. from an idempotent re-set or post-restart
        replay), this call is a no-op.  This prevents a single task being
        marked blocked multiple times from artificially inflating the trip
        counter — the design intent is "N *distinct* tasks transition to
        blocked", not "N writes that resolve to blocked".

        Evicts (task_id, timestamp) pairs older than
        ``park_stop_parked_window_hours * 3600`` seconds from the left of
        the deque.  O(k) where k is the number of expired entries (typically
        tiny).  The companion ``_blocked_task_ids_in_window`` set is kept in
        sync so de-dup checks remain O(1).
        """
        now = self._park_stop_clock()
        cutoff = now - self.config.park_stop_parked_window_hours * 3600

        # Evict expired (task_id, ts) pairs from the front of the deque,
        # keeping _blocked_task_ids_in_window consistent.
        while self._blocked_transitions and self._blocked_transitions[0][1] <= cutoff:
            evicted_id, _ = self._blocked_transitions.popleft()
            self._blocked_task_ids_in_window.discard(evicted_id)

        # De-dup: if this task is already counted in the window, skip.
        if task_id in self._blocked_task_ids_in_window:
            return

        self._blocked_transitions.append((task_id, now))
        self._blocked_task_ids_in_window.add(task_id)

    async def dispatch_tool(
        self,
        name: str,
        arguments: dict,
        *,
        timeout: float = 15,
    ) -> dict:
        """Route an MCP tool call through the injected session or HTTP fallback.

        When ``self._mcp_session`` is set (e.g. a ``_StubMcpSession`` in eval
        mode), the call is dispatched directly via its ``call_tool`` method.
        Otherwise the existing ``mcp_call`` HTTP path is used unchanged so
        production semantics, retries, and error handling are preserved.
        """
        if self._mcp_session is not None:
            return await self._mcp_session.call_tool(name, arguments, timeout=timeout)
        return await mcp_call(
            f'{self._memory_url}/mcp',
            'tools/call',
            {'name': name, 'arguments': arguments},
            timeout=timeout,
        )

    @staticmethod
    def _normalize_task_metadata(task: dict) -> None:
        """Coerce ``task['metadata']`` to a dict in place.

        The fused-memory wire format may surface metadata as a JSON string,
        a dict, or absent. Normalize once at this boundary so every consumer
        can assume ``isinstance(task['metadata'], dict)`` without re-parsing.
        The absent-vs-unreadable rule itself lives in
        ``shared.task_metadata_wire.coerce_task_metadata``.

        Absent metadata (``None``, a missing key, or ``''``) is the NORMAL
        shape (most tasks carry none) and stays silent — warning there would be
        pure noise, every tick.

        An UNREADABLE value collapses to ``{}`` LOUDLY: a WARNING names the task
        id, the discarded type and a truncated repr.  It warns rather than
        raises because this runs per task inside the scheduler's task-list
        normalisation, so one malformed task must not take down a whole tick.
        Silence, not the coercion, was the hazard: the dispatch-time cross-repo
        gate (``cross_repo_gate.classify_cross_repo``) depends on this signal to
        distinguish "no markers" from "markers unreadable" — without it a task
        whose metadata arrived as an unparseable string is waved through
        looking marker-free, with no trace that anything was dropped.
        """
        raw = task.get('metadata')
        meta = coerce_task_metadata(raw)
        if meta is None:
            logger.warning(
                'Task %s metadata discarded: not a dict or a JSON-object string '
                '(type=%s, repr=%.200r) — collapsing to {}; any markers it '
                'carried are NOT visible to downstream gates',
                task.get('id'), type(raw).__name__, raw,
            )
            meta = {}
        task['metadata'] = meta

    @staticmethod
    def is_deterministic(task: dict) -> bool:
        """Return True iff *task* is a deterministic-kind task.

        Reads ``task['metadata']['task_kind']`` and returns True when it equals
        ``'deterministic'``.  Tolerates missing/None metadata gracefully,
        mirroring the ``substrate_gate.carries_substrate_probe`` pattern
        (permissive on missing/malformed metadata rather than raising).

        This is the single source of truth used by:
          - ``Harness._run_slot`` (route to DeterministicRunner)
          - ``Scheduler._get_modules`` (no-lock, I4/B12)
          - ``Harness._action_teardown_and_set_status`` (restart stamp-clear)
        """
        metadata = task.get('metadata') or {}
        if not isinstance(metadata, dict):
            return False
        return metadata.get('task_kind') == 'deterministic'

    @staticmethod
    def _exempt_from_psi_hold(task: dict) -> bool:
        """Whether a dispatch-admission hold must still let *task* dispatch.

        A deterministic task is light (DA-D4); a main-health fix is the exit
        owner of every merge-waiter hold (DA-D10). Both decisions live in
        docs/prds/dispatch-admission-load-cap.md.
        """
        return Scheduler.is_deterministic(task) or is_main_health_fix(task)

    async def tasks_by_train(self, train_id: str) -> list[dict]:
        """Return tasks belonging to ``train_id``, sorted ascending by train.order (root→tip).

        δ₂ member-discovery helper (PRD §δ₂).  Performs a FRESH ``get_tasks``
        read — deliberately not a stateful cache — so callers always see the
        latest member statuses.  For a three-member train the round-trip cost
        is negligible, and a stale cache would cause the all-deferred check to
        fire on outdated data.

        **Active-only filter rationale (γ3b):** uses
        ``statuses=ACTIVE_TASK_STATUSES`` to reduce payload.  Terminal members
        are intentionally excluded:

        - *done* — group-merge is the atomic done-transition, so no member is
          ever ``done`` while ``_maybe_enqueue_group_merge`` evaluates this
          list.  The authoritative done check at merge time uses
          ``get_statuses`` (workflow.py ``_status_check``), so the
          discovery/verify split the PRD prescribes is already in place.
        - *cancelled* — a human-cancelled member is dropped from the returned
          list.  The remaining active members can then all reach
          ``merge-deferred``, causing the group-merge guard in
          ``_maybe_enqueue_group_merge`` to fire on the reduced set.  Whether
          a partially-cancelled train should still group-merge is a policy
          decision in the trigger (workflow.py:770), not in this helper.

        Args:
            train_id: The ``metadata.train.id`` value to filter by.  Returns
                ``[]`` immediately when falsy (avoids a spurious get_tasks
                round-trip for empty/None callers).

        Returns:
            List of task dicts whose ``metadata.train.id == train_id``, sorted
            ascending by ``metadata.train.order`` (root→tip).  Members whose
            ``order`` is missing or non-integer are sorted last
            deterministically (stable, no crash).
        """
        if not train_id:
            return []

        tasks = await self.get_tasks(statuses=ACTIVE_TASK_STATUSES)

        return sorted(
            [
                t for t in tasks
                if isinstance((t.get('metadata') or {}).get('train'), dict)
                and (t.get('metadata') or {}).get('train', {}).get('id') == train_id
            ],
            key=train_order_key,
        )

    @overload
    async def get_tasks(
        self,
        *,
        statuses: Iterable[str] | None = None,
        distinguish_failure: Literal[False] = False,
    ) -> list[dict]: ...
    @overload
    async def get_tasks(
        self,
        *,
        statuses: Iterable[str] | None = None,
        distinguish_failure: Literal[True],
    ) -> list[dict] | None: ...
    async def get_tasks(
        self,
        *,
        statuses: Iterable[str] | None = None,
        distinguish_failure: bool = False,
    ) -> list[dict] | None:
        """Fetch tasks from fused-memory/taskmaster.

        Args:
            statuses: Optional iterable of status strings to filter by (server-side
                SQL ``status IN (...)`` predicate).  When ``None`` (default), the
                argument is omitted and the server returns the full task tree —
                byte-identical to the previous behaviour.  Pass
                ``ACTIVE_TASK_STATUSES`` on hot paths to shrink the payload.
            distinguish_failure: When True, a read FAILURE (exception or parse
                error) returns ``None`` instead of the legacy fail-safe ``[]`` —
                letting the caller distinguish "fm is unreadable" from "the
                project genuinely has no tasks" (survey finding C3). Defaults
                to False so every existing caller keeps its byte-identical
                ``list[dict]`` contract.
        """
        try:
            arguments: dict = {'project_root': self._project_root}
            if statuses is not None:
                arguments['statuses'] = list(statuses)
            result = await self.dispatch_tool(
                'get_tasks',
                arguments,
                timeout=15,
            )
            tasks, tasks_err = parse_tool_result(result, 'tasks', list)
            if tasks_err is None and tasks is not None:
                for t in tasks:
                    if isinstance(t, dict):
                        self._normalize_task_metadata(t)
                return tasks
        except Exception as e:
            # logger.exception preserves the traceback + exception class so the
            # next time this fires we have more than str(e) to go on — str()
            # produces bare forms like "[Errno 2] No such file or directory"
            # with no indication of which layer raised it.
            logger.exception(
                'Failed to fetch tasks: %s: %s', type(e).__name__, e,
            )
        return None if distinguish_failure else []

    def blocked_writes_suppressed(self, task_id: str, /) -> bool:
        """True while a Table-B action teardown
        (harness.py::Harness._action_teardown_and_set_status) owns the row and
        this task's 'blocked' writes are absorbed."""
        return (
            self._callbacks.suppress_blocked_write is not None
            and self._callbacks.suppress_blocked_write(task_id)
        )

    async def set_task_status(
        self,
        task_id: str,
        status: str,
        *,
        done_provenance: dict | None = None,
        reopen_reason: str | None = None,
        claimant_run_id: str | None = None,
        heartbeat_at: str | None = None,
    ) -> None:
        """Update task status via fused-memory.

        Terminal-state enforcement lives on the server (fused-memory
        TaskInterceptor) — this method just forwards the call. Pass
        ``reopen_reason`` to exit a terminal status (done/cancelled);
        orchestrator automation never needs it.

        fused-memory rejects some transitions (terminal-exit gate,
        phantom-done gate, done_provenance validation) by returning a
        structured error dict rather than raising. We inspect the response
        and emit a WARNING so silent rejections don't leave tasks stuck in
        the wrong state.

        **Transient-failure retry.** When fused-memory's taskmaster child
        is restarting or the fused-memory process itself just crashed, the
        tool wrapper returns ``{'error': 'TimeoutError(...)', 'error_type':
        'TimeoutError'}`` (or similar).  Without this loop the workflow
        would treat the call as successful and proceed, leaving the task
        stranded in-progress.  Retry using the shared
        ``orchestrator.fm_retry.fm_retry_backoffs()`` schedule; raise on
        persistent transient failure
        so callers (notably ``handle_blast_radius_expansion``) can decide
        whether to release locks.

        ``claimant_run_id``/``heartbeat_at`` (task 2188, PRD
        task-status-authority C4/D4) are forwarded only when the caller
        supplies them — e.g. the dispatch-time pending->in-progress stamp —
        so every existing caller's wire payload is unaffected. Injected into
        ``arguments`` before the retry loop so a transient retry resends the
        same claimant stamp rather than silently dropping it. ``client_op_id``
        is minted there too, so fused-memory replays an outer retry of a
        write it already applied rather than applying it twice (task 2712).

        **Caller identity.** Every write sends ``agent_id`` =
        ``ORCHESTRATOR_MCP_IDENTITY``, placed before the retry loop for the
        same reason as ``claimant_run_id``. fused-memory serves stateless
        HTTP, where clientInfo never reaches a tools/call, so the identity
        must travel in the arguments. Without it, fused-memory's
        ``deterministic-*`` caller bar
        (``fused-memory/src/fused_memory/middleware/done_provenance_authz.py``)
        refuses the write as unidentified. The done-write journal row records
        this value. These writes now classify as ORCHESTRATOR rather than
        HUMAN in ``shared/src/shared/task_transitions.py::derive_actor_class``.
        Both classes map to the same ``_UNION``, so no legality verdict
        changes.
        """
        arguments: dict = {
            'id': task_id,
            'status': status,
            'project_root': self._project_root,
            'agent_id': ORCHESTRATOR_MCP_IDENTITY,
        }
        if done_provenance is not None:
            arguments['done_provenance'] = done_provenance
        if reopen_reason is not None:
            arguments['reopen_reason'] = reopen_reason
        arguments.update(_maybe_kwargs(
            None, claimant_run_id=claimant_run_id, heartbeat_at=heartbeat_at,
        ))

        # C3.2 (task 1620, β Pair E): action-teardown suppression guard.
        # When the Harness stamps _action_teardown_tasks for a task being killed
        # (park→deferred / restart→pending), absorb any racing 'blocked' write the
        # workflow may emit before the kill completes.  This guard MUST sit BEFORE
        # dispatch_tool so the write never reaches fused-memory — _record_blocked_transition
        # and _maybe_fire_park_stop_trip are then necessarily skipped for free.
        # (A guard placed at the post-write success branch :1190 would still let the
        # write reach fused-memory, defeating C3.2.)
        if status == 'blocked' and self.blocked_writes_suppressed(task_id):
            logger.info(
                'set_task_status(%s, blocked): suppressed by action-teardown — skipping write',
                task_id,
            )
            return

        maybe_inject_client_op_id('tools/call', {'name': 'set_task_status', 'arguments': arguments})
        backoffs = fm_retry_backoffs()
        attempts = len(backoffs) + 1
        last_rejection: str | None = None
        for attempt in range(attempts):
            try:
                response = await self.dispatch_tool(
                    'set_task_status', arguments, timeout=15,
                )
            except Exception as e:
                logger.exception(
                    'set_task_status(%s, %s) raised on attempt %d/%d: %s: %s',
                    task_id, status, attempt + 1, attempts,
                    type(e).__name__, e,
                )
                last_rejection = f'{type(e).__name__}: {e}'
                if attempt < len(backoffs):
                    await asyncio.sleep(backoffs[attempt])
                continue

            rejection = extract_rejection(response)
            if rejection is None:
                # Success — record the blocked transition if applicable and
                # fire the park-stop trip check.  These must run before return
                # so that every confirmed write is counted exactly once.
                if status == 'blocked':
                    self._record_blocked_transition(task_id)
                    self._maybe_fire_park_stop_trip()
                return  # success
            last_rejection = rejection
            if not is_transient_rejection(rejection):
                # Non-transient rejection: classify and raise so callers can
                # react instead of finding out via a divergent on-disk state.
                # Two terminal-target carve-outs preserve idempotency:
                #   1. ``terminal_exit_rejected`` for a TERMINAL target with
                #      no reopen_reason — the server treats this as a no-op,
                #      not a contradiction. Log and return.
                #   2. ``terminal_exit_rejected`` when the caller passed
                #      reopen_reason — the caller already acknowledged the
                #      terminal state; surface as a warning.
                structured = extract_structured_rejection(response)
                error_code = (
                    str(structured.get('error', ''))
                    if isinstance(structured, dict)
                    else ''
                )
                from_status = (
                    str(structured['from_status'])
                    if isinstance(structured, dict) and structured.get('from_status')
                    else None
                )
                if error_code == 'terminal_exit_rejected':
                    # Terminal classification reuses the shared TERMINAL_STATUSES
                    # set (imported above) rather than a separate local copy.
                    if status in TERMINAL_STATUSES or reopen_reason is not None:
                        logger.warning(
                            'set_task_status(%s, %s) rejected by fused-memory: %s',
                            task_id, status, rejection,
                        )
                        return
                    raise TerminalExitRejection(
                        task_id=task_id,
                        old_status=from_status or '',
                        target_status=status,
                        raw=rejection,
                    )
                if error_code == 'done_gate_missing_files':
                    missing = []
                    if isinstance(structured, dict):
                        raw_missing = structured.get('missing_files') or []
                        if isinstance(raw_missing, list):
                            missing = [
                                m for m in raw_missing if isinstance(m, str)
                            ]
                    raise DoneGateRejection(
                        task_id=task_id,
                        missing_files=missing,
                        raw=rejection,
                    )
                if error_code in (
                    'done_provenance_required',
                    'done_provenance_invalid',
                ):
                    raise ProvenanceValidationRejection(
                        task_id=task_id,
                        error_code=error_code,
                        raw=rejection,
                    )
                if error_code == 'done_evidence_stale':
                    # reviewer_comprehensive amendment (task 2677,
                    # code_duplication): compute the dict-or-empty guard
                    # once instead of repeating `if isinstance(structured,
                    # dict) else ''` per field. `structured` is guaranteed
                    # to be a dict here (error_code is only ever
                    # 'done_evidence_stale' when structured.get('error', '')
                    # produced that string, which requires `structured` to
                    # already be a dict — see the error_code assignment
                    # above), so `s` below is never actually the `{}`
                    # fallback in practice; it exists for defensive/typing
                    # symmetry with the sibling branches.
                    s = structured if isinstance(structured, dict) else {}
                    raise StaleEvidenceRejection(
                        task_id=task_id,
                        evidence_commit=str(s.get('evidence_commit', '')),
                        evidence_committed_at=str(s.get('evidence_committed_at', '')),
                        reopen_at=str(s.get('reopen_at', '')),
                        agent_id=str(s.get('agent_id', '')),
                        raw=rejection,
                    )
                # Any other non-transient rejection: raise the family base
                # so callers can catch SetTaskStatusRejected uniformly.
                raise SetTaskStatusRejected(
                    task_id=task_id,
                    error_code=error_code or 'unknown',
                    raw=rejection,
                    old_status=from_status,
                    target_status=status,
                )
            logger.info(
                'set_task_status(%s, %s) transient rejection '
                '(attempt %d/%d): %s — retrying',
                task_id, status, attempt + 1, attempts, rejection,
            )
            if attempt < len(backoffs):
                await asyncio.sleep(backoffs[attempt])

        raise RuntimeError(
            f'set_task_status({task_id}, {status}) failed after '
            f'{attempts} transient retries: {last_rejection}'
        )

    async def set_task_claimant(
        self,
        task_id: str,
        *,
        claimant_run_id: str | None = _CLAIMANT_ABSENT,  # type: ignore[assignment]
        heartbeat_at: str | None = _CLAIMANT_ABSENT,  # type: ignore[assignment]
    ) -> None:
        """Stamp/refresh/clear claimant_run_id/heartbeat_at without touching status.

        Dedicated status-untouching path (task 2188, PRD
        task-status-authority C4/D4) for the two write shapes that must NOT
        go through ``set_task_status``: the periodic heartbeat refresh (a
        repeated in-progress write would needlessly re-run the status-FSM
        gate) and the release-time clear (a terminal task's status write
        would hit the terminal-exit gate). Dispatches the dedicated
        ``set_task_claimant`` MCP tool, which never gates on status.

        Each kwarg is independently tri-state: omitting it leaves the
        argument out of the wire payload entirely (server-side untouched),
        while an explicit ``None`` is sent as JSON ``null`` (clear).  A bare
        default of ``None`` could not express this distinction since
        ``None`` is itself the clear value — see ``_CLAIMANT_ABSENT``.

        Best-effort: any exception (including a raised transient MCP error,
        or a rejection embedded in the response, an ``isError`` reply
        included) is logged and swallowed.
        Unlike ``set_task_status``, a lost heartbeat/clear does not strand
        the caller — a missed refresh self-corrects on the next cadence
        tick, and a missed clear self-heals (next heartbeat, or W10's
        stranded-task sweep).
        """
        arguments: dict = {'id': task_id, 'project_root': self._project_root}
        arguments.update(_maybe_kwargs(
            _CLAIMANT_ABSENT, claimant_run_id=claimant_run_id, heartbeat_at=heartbeat_at,
        ))
        try:
            response = await self.dispatch_tool('set_task_claimant', arguments, timeout=15)
            rejection = extract_rejection(response)
            if rejection is not None:
                logger.warning(
                    'set_task_claimant(%s) rejected by fused-memory: %s',
                    task_id, rejection,
                )
        except Exception as e:
            logger.warning(
                'set_task_claimant(%s) failed (non-fatal, best-effort): %s: %s',
                task_id, type(e).__name__, e,
            )

    async def clear_claim_then_set_status(self, task_id: str, status: str) -> None:
        """Clear a DEAD claimant, then write ``status``.

        Precondition: the caller has established that the claimant is not
        live; on a live claim this un-claims a running workflow (task 2588).
        The clear is best-effort and never blocks the write, which raises on
        rejection exactly as :meth:`set_task_status` does. Why the clear comes
        first: docs/prds/claimant-invariant-enforcement.md, D2 and the G7
        walk's ``status-matches-liveness`` entry.
        """
        await self.set_task_claimant(task_id, claimant_run_id=None, heartbeat_at=None)
        await self.set_task_status(task_id, status)

    async def mark_done(
        self,
        task_id: str,
        *,
        kind: str,
        sha: str,
        note: str | None = None,
    ) -> None:
        """Set ``task_id`` done with verified ``done_provenance``.

        Centralises the provenance-construction shape shared by every
        workflow / harness call site that marks a task done.  ``sha`` is
        mandatory: a ``kind='merged'`` (or ``'found_on_main'``) without a
        commit is a workflow bug, not a normal case — the server's
        provenance gate would reject it anyway.

        Exceptions from ``set_task_status`` propagate; callers handle the
        rejection family explicitly so a stuck-done can never be silently
        swallowed.
        """
        provenance: dict[str, str] = {'kind': kind, 'commit': sha}
        if note is not None:
            provenance['note'] = note
        await self.set_task_status(
            task_id, 'done', done_provenance=provenance,
        )

    async def get_status(self, task_id: str) -> str | None:
        """Return the current status of ``task_id``, or ``None`` on failure.

        Replaces the old client-side status cache. Each call is a fresh MCP
        round-trip; fused-memory's warm get_task is ~30 ms, so this is cheap
        at the handful of decision points that actually need the truth
        (post-steward terminal check). A non-task id is answered locally
        with ``None``, without a round trip.
        """
        if not self._is_task_id(task_id):
            logger.debug('get_status(%r): not a task id, not dispatched', task_id)
            return None
        try:
            result = await self.dispatch_tool(
                'get_task',
                {'id': task_id, 'project_root': self._project_root},
                timeout=15,
            )
        except Exception as e:
            logger.exception(
                'Failed to get task %s status: %s: %s',
                task_id, type(e).__name__, e,
            )
            return None
        status, status_err = parse_tool_result(result, 'status', str)
        return status if status_err is None else None

    async def get_task(self, task_id: str) -> dict | None:
        """Return the task dict with metadata normalised, or ``None`` on failure or absence.

        A fused-memory error reply (``{'error', 'error_type'}``:
        TaskNotFoundError for a deleted task, server faults) is never a task
        row. A non-task id, such as a synthetic escalation anchor, is answered
        locally without a round trip. Callers that must tell absence from
        failure call :meth:`read_task`.
        """
        read = await self.read_task(task_id)
        return read.task if isinstance(read, TaskFound) else None

    async def read_task(self, task_id: str) -> TaskRead:
        """Read one task for a caller that must tell absence from failure.  Never raises.

        The outcome taxonomy lives in ``shared/src/shared/task_read.py``. A
        non-task id is a failed read answered locally, never dispatched.
        """
        if not self._is_task_id(task_id):
            logger.debug('get_task(%r): not a task id, not dispatched', task_id)
            return TaskReadFailed(f'not a task id: {task_id!r}')
        try:
            result = await self.dispatch_tool(
                'get_task',
                {'id': task_id, 'project_root': self._project_root},
                timeout=15,
            )
        except Exception as e:
            logger.exception(
                'Failed to get task %s: %s: %s',
                task_id, type(e).__name__, e,
            )
            return TaskReadFailed(f'get_task dispatch raised {type(e).__name__}: {e}')
        read = parse_get_task_result(result)
        if isinstance(read, TaskFound):
            task = dict(read.task)
            self._normalize_task_metadata(task)
            return TaskFound(task)
        if isinstance(read, TaskAbsent):
            logger.info('get_task(%s): fused-memory reports no such task', task_id)
        else:
            logger.warning('get_task(%s): could not read the task: %.300s', task_id, read.reason)
        return read

    async def submit_task(self, arguments: dict, *, timeout: float = 30) -> SubmitOutcome:
        """Submit one task to fused-memory and return its typed outcome.

        ``project_root`` defaults to this scheduler's root.  A dispatch
        exception is returned as ``SubmitFailed``, never raised.  The outcome
        taxonomy lives in ``shared/src/shared/task_submit.py::SubmitOutcome``.
        """
        call_arguments = dict(arguments)
        call_arguments.setdefault('project_root', self._project_root)
        try:
            result = await self.dispatch_tool('submit_task', call_arguments, timeout=timeout)
        except Exception as e:
            logger.exception('Failed to submit task: %s: %s', type(e).__name__, e)
            return SubmitFailed(f'submit_task dispatch raised {type(e).__name__}: {e}')
        return parse_submit_task_result(result)

    async def get_statuses(
        self, ids: list[str] | None = None
    ) -> tuple[dict[str, str], Exception | None]:
        """Return a ``(statuses, error)`` tuple from fused-memory.

        Uses the ``get_statuses`` MCP tool which returns ~95% less data than
        ``get_tasks``.  Suitable for hot-loop callers that only need status.

        Args:
            ids: Optional list of task ids to filter by (unknown ids silently
                 omitted).  Pass ``None`` for all tasks.

        Returns:
            A ``(statuses, error)`` tuple.  On success: ``({id: status}, None)``.
            On any failure: ``({}, exception)``.  Error state lives on the stack
            — no shared mutable attribute, safe under concurrent callers.

        The first request is unpaged.  A reply whose ``pagination`` says more
        remains is walked to the whole map by
        ``shared/src/shared/status_paging.py::walk_status_pages``, and any
        failure mid-walk is ``({}, err)``: a partial map is never returned.
        """
        arguments: dict = {'project_root': self._project_root}
        if ids is not None:
            arguments['ids'] = list(ids)

        async def _page(offset: int) -> StatusPage[str]:
            return read_status_page(await self.dispatch_tool(
                'get_statuses', status_page_arguments(arguments, offset), timeout=15,
            ))

        try:
            return await walk_status_pages(_page, self._project_root), None
        except EnvelopeParseError as e:
            return {}, e
        except Exception as e:
            logger.exception(
                'Failed to fetch task statuses: %s: %s', type(e).__name__, e,
            )
            return {}, e

    async def get_external_statuses(
        self, deps: list[str]
    ) -> tuple[dict[str, str], Exception | None]:
        """Return a ``(statuses, error)`` tuple for a list of cross-project deps.

        Issues a single ``get_external_statuses`` MCP call (no ``project_root``
        — the tool is cross-project by design).  The dep strings are passed
        verbatim; the returned dict is keyed by those same dep strings.

        Sentinels returned by the tool (``unknown_project``, ``unknown_task``,
        ``malformed``) are surfaced as-is — the caller decides policy.

        Returns:
            ``({dep: status}, None)`` on success (all requested dep keys present).
            ``(partial_dict, ExternalResolverError)`` when the response dict is
            missing one or more requested dep keys (resolver-degraded; partial
            dict preserved for logging but error slot forces fail-safe wait).
            ``({}, ExternalResolverError)`` when ``parse_tool_result``
            returns a parse error (inner payload not a dict, unparseable JSON,
            or no text block).
            ``({}, exception)`` on any raised exception — transient raises are
            swallowed into the error slot (fail-safe; caller should skip policy
            effects).

        The producer (``get_external_statuses`` in fused-memory) returns a FLAT
        ``{dep: status}`` dict — no ``'statuses'`` wrapper.  Parsed via
        ``parse_tool_result(result, None, dict)`` (whole-inner-dict mode).
        """
        try:
            arguments: dict = {'deps': list(deps)}
            result = await self.dispatch_tool(
                'get_external_statuses', arguments, timeout=15
            )
            statuses, parse_err = parse_tool_result(result, None, dict)
            if parse_err is not None:
                # primitive already emitted the WARNING; preserve ExternalResolverError type.
                return {}, ExternalResolverError(str(parse_err))
            assert statuses is not None  # invariant: parse_tool_result → (None, err) | (value, None)
            # Guard: the real tool always keys its response by the verbatim
            # dep string and always sets a value (real status or a sentinel).
            # A missing dep key is a genuine contract violation, not normal
            # operation, so treat it as resolver-degraded (fail-safe wait).
            missing = [d for d in deps if d not in statuses]
            if missing:
                msg = (
                    f'get_external_statuses: response missing {len(missing)}'
                    f' of {len(deps)} requested dep keys '
                    f'(sample: {missing[:3]!r}) — resolver-degraded; '
                    'fail-safe wait this tick'
                )
                logger.warning(msg)
                return statuses, ExternalResolverError(msg)
            return statuses, None
        except Exception as e:
            logger.exception(
                'Failed to fetch external dep statuses: %s: %s',
                type(e).__name__,
                e,
            )
            return {}, e

    _EXTERNAL_SENTINEL_STATUSES: frozenset[str] = frozenset(
        {'unknown_project', 'unknown_task', 'malformed'}
    )

    def _note_external_hold(
        self,
        task_id: str,
        *,
        cause: str,
        threshold: int,
        detail: str | None = None,
    ) -> None:
        """Bump the hold-streak for ``task_id`` and emit an event at the threshold.

        Called once per held tick (either ``'resolver_degraded'`` or
        ``'deps_live'``).  Emits ``EventType.external_dep_gate_held`` the
        first time the streak reaches ``threshold`` and on each subsequent
        ``threshold``-multiple tick, so the event is durable and bounded.

        Does NOT touch ``_external_unresolved_counts`` (sentinel-counter)
        — that counter is owned by the sentinel-escalation path.
        """
        # Reset when the cause changes so emitted events always reflect a
        # single consecutive-run cause, not a mixed accumulation.
        streak = self._streak_hold.touch(task_id, cause=cause)
        if streak >= threshold and streak % threshold == 0:
            logger.warning(
                'Task %s: external-dep gate has held dispatch for %d consecutive '
                'ticks (cause=%r, threshold=%d)',
                task_id,
                streak,
                cause,
                threshold,
            )
            if self.event_store is not None:
                self.event_store.emit(
                    EventType.external_dep_gate_held,
                    task_id=task_id,
                    data={'cause': cause, 'ticks': streak, 'detail': detail},
                )

    def _note_delivered_hold(
        self,
        task_id: str,
        *,
        detail: dict | None = None,
    ) -> None:
        """Bump the delivered-check hold-streak for ``task_id`` and emit a
        hold-visibility event.

        Called once per tick a dependent is withheld because a done/
        cancelled local dep's ``metadata.delivered_checks`` cache entry is
        cached ``False`` (ran-and-FAILED — never for errored/absent
        withholds, which are a pure fail-safe wait with no visibility
        spam). Unlike :meth:`_note_external_hold`, the EVENT has NO
        threshold gate: task 2580 (delta) has no ``grace_cycles`` config
        yet, so every held tick both bumps ``_streak_delivered_hold`` and
        emits ``EventType.delivered_check_gate_held`` with the running
        streak count — task 2583 (epsilon) layers threshold-gated
        escalation on top with its own counter, consuming ``detail`` from
        this event.

        ``detail`` should name the failed check (name/dep_id/main_sha/kind)
        so epsilon's escalation payload can identify exactly what failed.

        The WARNING *log* line, unlike the event, IS bounded
        (reviewer_comprehensive amendment): a steady-state hold (a failing
        check that stays failing until a fix lands on main) would otherwise
        log one WARNING per tick indefinitely.  Only the first tick of a
        hold episode (``streak == 1``) logs at WARNING; every subsequent
        held tick logs the identical message at DEBUG instead — mirrors the
        module's ``_streak_milestone_malformed`` "warn once" precedent.
        Durable per-tick visibility (for epsilon and for dashboards) still
        comes from the event, which is unaffected by this log-level split.
        """
        streak = self._streak_delivered_hold.bump(task_id)
        log = logger.warning if streak == 1 else logger.debug
        log(
            'Task %s: delivered-check gate has held dispatch for %d consecutive '
            'ticks (detail=%r)',
            task_id,
            streak,
            detail,
        )
        if self.event_store is not None:
            self.event_store.emit(
                EventType.delivered_check_gate_held,
                task_id=task_id,
                data={'ticks': streak, 'detail': detail},
            )

    async def _apply_external_dep_policy(
        self,
        pending_tasks: list[dict],
        external_cache: dict[str, str],
        external_err: Exception | None,
    ) -> None:
        """Side-effecting pass over pending tasks' external deps.

        Run ONCE per tick from ``acquire_next``.  Per-task per-dep:

        - ``done`` → satisfied; no action.
        - ``cancelled`` → invoke ``_on_external_dep_block`` immediately with
          ``EXTERNAL_DEP_CANCELLED`` prefix (invariant 2 — strict escalation).
        - ``unknown_project`` / ``unknown_task`` / ``malformed`` → increment the
          per-(task, dep) unresolved counter; escalate at threshold with
          ``EXTERNAL_DEP_UNRESOLVED`` prefix; counter resets when the dep
          resolves to a real (non-sentinel) status.
        - Other live status (``pending``, ``in-progress``, …) → wait silently;
          reset the sentinel counter for that (task, dep) pair (the dep is now
          resolvable even if not done).
        - ``external_err is not None`` → short-circuit; no counter increment,
          no escalation (fail-safe wait — resolver will retry next tick).

        **Recovery note**: once ``_on_external_dep_block`` sets a task to
        ``blocked``, the task leaves ``pending`` and this policy no longer
        evaluates it.  Recovery requires manual unblock (set the task back to
        ``pending`` after confirming the upstream dep is resolvable).  This is
        intentional for ``cancelled`` deps (permanently terminal) and
        conservative-but-safe for sentinel deps (transient resolution lag may
        require manual intervention).  The ``EXTERNAL_DEP_UNRESOLVED``
        escalation detail text prompts the human accordingly.

        This method must NOT be called from ``_deps_satisfied`` or
        ``_eligible_for_dispatch``.  Those are pure predicates called per-candidate;
        side effects here would N-fire per tick.
        """
        threshold = self.config.max_external_dep_unresolved_cycles

        if external_err is not None:
            # Resolver-degraded tick: fail-safe wait with visibility at threshold.
            # - NO sentinel-counter bumps (fail-safe invariant from task 1580).
            # - Bump hold streak for every pending task with external deps so the
            #   hold becomes dashboard-visible once it persists too long.
            # - Also bump the per-task resolver-degraded consecutive-tick counter
            #   (_external_resolver_degraded_counts).  At threshold, escalate via
            #   _on_external_dep_block(category='infra_issue') — a PERMANENT
            #   resolver/parse/transport failure must reach a human (task 1855).
            #
            # NOTE — blast radius: a resolver outage that lasts N consecutive
            # ticks (N = max_external_dep_unresolved_cycles) terminally blocks
            # ALL pending tasks that have external_deps in the same tick.  Each
            # requires manual re-pending after the resolver/dep is fixed.  This
            # is intentional "prefer-loud" design: a silent, permanent outage is
            # worse than noisy recovery work.  Operators who want a longer
            # tolerance window should raise max_external_dep_unresolved_cycles.
            for task in pending_tasks:
                task_id = str(task.get('id', '?'))
                external_deps: list = task_external_deps(task)
                if not external_deps:
                    continue
                count = self._streak_resolver_degraded.bump(task_id)
                if count >= threshold:
                    # Pop so the next crossing (if it persists) fires again —
                    # mirrors the sentinel re-fire pattern.
                    self._streak_resolver_degraded.clear(task_id)
                    if self._callbacks.on_external_dep_block is not None:
                        summary = (
                            f'EXTERNAL_DEP_RESOLVER_DEGRADED: task {task_id} — '
                            f'external-dep resolver degraded for {count} consecutive ticks'
                        )
                        detail = (
                            f'The external-dep resolver failed for {count} consecutive '
                            f'ticks (threshold={threshold}).  This indicates a persistent '
                            f'resolver/parse/transport failure, not a transient blip.  '
                            f'Task {task_id} is gated until the resolver recovers.  '
                            f'Once the underlying issue is fixed, manually set task '
                            f'{task_id} back to pending to reopen it — blocked tasks '
                            f'are not re-evaluated automatically.  '
                            f'(prefer-loud backstop, task 1855)'
                        )
                        await self._callbacks.on_external_dep_block(
                            task_id,
                            summary=summary,
                            detail=detail,
                            category='infra_issue',
                        )
                        # Clear the hold streak so no spurious gate_held event fires
                        # for a task being terminally blocked (mirrors blocked_this_tick
                        # suppression in the non-degraded branch).
                        self._streak_hold.clear(task_id)
                        continue
                    else:
                        logger.warning(
                            'Task %s: external-dep resolver degraded for %d consecutive '
                            'ticks (threshold=%d) — no _on_external_dep_block callback '
                            'installed; falling through to visibility-only hold event',
                            task_id,
                            count,
                            threshold,
                        )
                self._note_external_hold(
                    task_id,
                    cause='resolver_degraded',
                    threshold=threshold,
                    detail=str(external_err),
                )
            return

        for task in pending_tasks:
            task_id = str(task.get('id', '?'))
            external_deps: list = task_external_deps(task)
            # Resolver succeeded this tick → reset the resolver-degraded
            # consecutive-tick streak so only CONSECUTIVE degraded ticks count
            # toward escalation.  A transient blip that self-heals never
            # escalates (task 1855 — prefer-loud backstop).
            self._streak_resolver_degraded.clear(task_id)
            # Track whether any dep left this task held in a live (non-done,
            # non-sentinel) status this tick — used to drive hold-streak
            # visibility after the dep loop.
            held_live = False
            # Set True in the cancelled / threshold-crossing-sentinel branches
            # so the post-loop hold-streak code knows not to emit a spurious
            # 'deps_live' gate-held event for a task being terminally blocked.
            blocked_this_tick = False
            for dep in external_deps:
                status = external_cache.get(dep)

                if status == 'done':
                    # Satisfied — reset any accumulated sentinel counter.
                    self._streak_external_unresolved.clear((task_id, dep))

                elif status == 'cancelled':
                    # Strict immediate escalation — no counter increment.
                    self._streak_external_unresolved.clear((task_id, dep))
                    summary = (
                        f'EXTERNAL_DEP_CANCELLED: task {task_id} blocked — '
                        f'external dep {dep!r} is cancelled'
                    )
                    detail = (
                        f'Cross-project dep {dep!r} reached terminal status '
                        f'cancelled.  Task {task_id} cannot proceed; it should '
                        f'be re-architected or cancelled itself.'
                    )
                    if self._callbacks.on_external_dep_block is not None:
                        await self._callbacks.on_external_dep_block(
                            task_id,
                            summary=summary,
                            detail=detail,
                            category='dependency_discovered',
                        )
                    else:
                        logger.warning(
                            'External dep %r cancelled for task %s — '
                            'no _on_external_dep_block callback installed',
                            dep,
                            task_id,
                        )
                    blocked_this_tick = True

                elif status in self._EXTERNAL_SENTINEL_STATUSES:
                    # Unknown/malformed — grace-then-escalate counter.
                    count = self._streak_external_unresolved.bump((task_id, dep))
                    if count >= threshold:
                        # Pop so the next crossing (if it persists) fires again.
                        self._streak_external_unresolved.clear((task_id, dep))
                        summary = (
                            f'EXTERNAL_DEP_UNRESOLVED: task {task_id} — '
                            f'dep {dep!r} unresolvable for {count} ticks '
                            f'(status={status!r})'
                        )
                        detail = (
                            f'Cross-project dep {dep!r} has returned sentinel '
                            f'{status!r} for {count} consecutive ticks '
                            f'(threshold={threshold}).  The dep string may be '
                            f'malformed, or the referenced project/task may not '
                            f'exist.  Task {task_id} is gated until resolved.  '
                            f'Once the dep is resolvable or done, manually set '
                            f'task {task_id} back to pending to reopen it — '
                            f'blocked tasks are not re-evaluated automatically.'
                        )
                        if self._callbacks.on_external_dep_block is not None:
                            await self._callbacks.on_external_dep_block(
                                task_id,
                                summary=summary,
                                detail=detail,
                                category='dependency_discovered',
                            )
                        else:
                            logger.warning(
                                'External dep %r unresolved x%d for task %s — '
                                'no _on_external_dep_block callback installed',
                                dep,
                                count,
                                task_id,
                            )
                        blocked_this_tick = True
                    else:
                        logger.debug(
                            'Task %s: external dep %r status=%r (%d/%d ticks) — '
                            'waiting silently',
                            task_id,
                            dep,
                            status,
                            count,
                            threshold,
                        )

                else:
                    # Any other live status (pending, in-progress, blocked, …):
                    # wait silently and reset the sentinel counter so transient
                    # blips don't accumulate.  Mark this task as held by a live
                    # dep so we can emit a visibility event if this persists.
                    self._streak_external_unresolved.clear((task_id, dep))
                    held_live = True

            # After the dep loop: drive the hold-streak for live-status holds.
            # - If any dep held the task live AND no terminal action fired this
            #   tick: bump+emit streak (genuinely waiting).
            # - Otherwise (all deps done, OR task was blocked via
            #   cancelled/threshold-sentinel): pop the streak.  A blocked task
            #   is not "still waiting" so gate_held must not fire for it.
            if held_live and not blocked_this_tick:
                self._note_external_hold(
                    task_id,
                    cause='deps_live',
                    threshold=threshold,
                )
            else:
                self._streak_hold.clear(task_id)

    async def _resolve_main_sha(self) -> str | None:
        """Resolve the current commit SHA of ``main`` via ``git rev-parse``.

        Returns ``None`` on any git error (non-zero exit, or the subprocess
        call itself raising) so :meth:`_compute_delivered_check_cache` can
        fail-safe to an empty projection for the tick rather than caching a
        delivered-check result against an unresolved ref.
        """
        try:
            rc, out, err = await git_ops._run(
                ['git', '-C', self._project_root, 'rev-parse', 'main']
            )
        except Exception as e:
            logger.warning(
                '_resolve_main_sha: git rev-parse main raised: %s: %s',
                type(e).__name__, e,
            )
            return None
        if rc != 0:
            logger.warning(
                '_resolve_main_sha: git rev-parse main failed rc=%d stderr=%r', rc, err
            )
            return None
        return out.strip() or None

    async def _compute_delivered_check_cache(
        self,
        pending_tasks: list[dict],
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict],
        terminal_dep_records: dict[str, dict] | None = None,
    ) -> dict[str, bool]:
        """Per-tick sweep for the delivered-check dep-gate (capability-
        delivered-checks PRD, task delta).

        Evaluates every distinct TERMINAL local dep carrying a truthy
        ``metadata.delivered_checks`` — collected across *pending_tasks* —
        against the committed ``main`` tree, and returns the
        ``{dep_task_id: passed}`` projection that :meth:`_deps_satisfied`'s
        ``delivered_check_cache`` arm consults. Run ONCE per tick from
        ``_phase_delivered_check_gate``.

        Resolves ``git rev-parse main`` (:meth:`_resolve_main_sha`) AT MOST
        ONCE, and ONLY when at least one pending task has a checked
        terminal dep — the common case (no delivered-checks tasks) pays
        zero git cost. Only a DELIVERED (``True``) result is cached
        persistently, on ``self._delivered_check_cache``, keyed
        ``(dep_task_id, main_sha, descriptor_digest)`` — the third element
        being ``_delivered_checks_descriptor_digest(checks)``, a canonical-
        JSON sha256 of the dep's whole ``metadata.delivered_checks`` list
        (task 2975) — caching is sound there because a capability present
        at a fixed SHA and descriptor stays present (monotone-safe).
        FAILED is deliberately NEVER cached (REFILE of task 2782/2783): a
        ``git grep`` observation can transiently miss the same SHA (e.g. a
        race with a concurrent write during the merge that produced it, or
        a read microseconds before the pattern becomes visible at that
        ref) even though the capability is actually present, so a FAILED
        result is re-run every sweep — symmetric with the uncached ERRORED
        fail-safe path below — letting it flip to DELIVERED at the SAME SHA
        instead of wedging until main advances. Two independent self-heal
        paths keep a stale cached DELIVERED from ever wedging the gate:
        when main DOES advance, stale-SHA cache entries are pruned (a
        capability landing on main is picked up the very next tick with no
        operator action either way); and when an operator corrects a dep's
        descriptor (pattern/paths/script) at a FIXED sha, the changed digest
        makes the prior sweep's cache entry a MISS, forcing re-evaluation on
        the very next tick instead of waiting for main to advance
        (esc-2911-1/2). Each sweep also prunes any sibling digest-variant
        entries left behind for the SAME ``(dep_task_id, main_sha)`` by an
        earlier descriptor, bounding cache growth to one variant per
        ``(dep, sha)`` rather than accumulating one entry per historical
        edit.
        A per-tick budget
        (``config.delivered_checks.max_checks_per_tick``) bounds worst-case
        runner fan-out: a dep whose checks don't all complete within budget
        is left uncached (fail-safe wait, retried next tick) — EXCEPT the
        first dep this sweep actually evaluates (i.e. not served from
        cache), which always runs ALL of its checks to completion
        regardless of budget (reviewer_comprehensive amendment). Without
        this guarantee, a dep whose OWN check count is >= budget would hit
        the cap at the same relative position on every single sweep (since
        ``used`` resets to 0 each tick and dict iteration order is stable)
        and could never resolve — permanently starving its dependent even
        though nothing is actually wrong with the check (the config allows
        ``max_checks_per_tick=1``, making this easy to trigger). Exceeding
        the budget this way logs a bounded WARNING so a mis-sized budget is
        operator-visible; a later (non-first) dep in the same sweep is
        still deferred exactly as before once the budget is spent.

        Also drives ``_note_delivered_hold`` / ``_streak_delivered_hold``
        visibility, decided from THIS tick's projection: a dependent with a
        checked dep that resolved definitively ``False`` (ran-and-FAILED)
        gets a hold event; a dependent whose every checked dep resolved
        ``True`` has its hold streak cleared. A dependent with a dep that's
        absent from the projection this tick (errored / over-budget / not
        yet evaluated) is left untouched — pure fail-safe wait, no
        visibility spam (mirrors row 7's "no streak bump" semantics). Since
        FAILED is never cached, every FAILED dep is freshly evaluated every
        sweep, so the identity of the check that actually failed is always
        available fresh from the per-tick ``fail_detail_by_dep`` local
        built in this same sweep, rather than reconstructed from the dep's
        first ``delivered_checks`` entry — a multi-check dep's hold detail
        always names the check that actually failed, not just its first
        entry.

        A dep left uncached because at least one check ERRORED (and none
        FAILED) bumps a separate, diagnostic-only
        ``self._delivered_check_error_streak[dep_id]`` counter and logs at
        WARNING once ``_DELIVERED_CHECK_ERROR_LOG_THRESHOLD`` consecutive
        sweeps are reached (DEBUG below that / after) — reviewer_comprehensive
        amendment: a persistently-misconfigured check (bad regex/path,
        missing/non-executable script) would otherwise be silently stuck
        forever with zero operator-facing signal. This counter/log is
        SEPARATE from ``_streak_delivered_hold`` /
        ``delivered_check_gate_held`` — row 7's "no hold event, no streak
        bump" dispatch-gate contract for errored is unchanged. The runner is
        NOT backed off while ERRORED: every sweep re-evaluates an uncached
        dep's checks so a fix landing on main self-heals the very next tick.

        Side-effecting (mutates ``self._delivered_check_cache``, bumps/
        clears ``self._streak_delivered_hold``) — like
        ``_apply_external_dep_policy``, this must NOT be called from
        ``_deps_satisfied`` / ``_eligible_for_dispatch``. Those are pure
        predicates called per-candidate; side effects here would N-fire.

        *terminal_dep_records* (task 2692, δ/ε follow-up) is an additive
        fallback source consulted ONLY when a dep is absent from
        *tasks_by_id* — the active-only ``get_tasks`` fetch that seeds
        *tasks_by_id* excludes done/cancelled producers, so a just-completed
        dep is genuinely missing there even though ``status_map`` (backfilled
        separately) already knows it's terminal. When the dep record is
        already present in *tasks_by_id*, this fallback is never consulted.
        Defaults to ``None``, in which case a dep missing from *tasks_by_id*
        is simply skipped — byte-identical to before this param existed. A
        dep whose record is absent from BOTH sources (e.g. a failed
        ``get_task`` fetch upstream in ``_phase_backfill_terminal_dep_records``,
        which logs a bounded WARNING for it) is likewise skipped — a
        conscious fail-OPEN, not a silent gap; see the skip site below.
        """
        sweep = await self._read_delivered_checks(
            pending_tasks, status_map, tasks_by_id, terminal_dep_records,
        )
        return await self._apply_delivered_check_sweep(sweep, status_map)

    async def _read_delivered_checks(
        self,
        pending_tasks: list[dict],
        status_map: Mapping[str, str],
        tasks_by_id: Mapping[str, dict] | None,
        terminal_dep_records: Mapping[str, dict] | None,
    ) -> DeliveredCheckSweep:
        """The read part of :meth:`_compute_delivered_check_cache`: evaluate, write nothing.

        A DELIVERED verdict cached for main's sha and the dep's descriptor
        digest is served by key; every other checked dep runs its checks
        under the per-sweep budget, first-dep guarantee and per-check timeout.
        """
        tasks_by_id = tasks_by_id or {}

        # The distinct terminal local deps carrying delivered_checks across
        # all pending tasks, and which dependent(s) care about each.
        checked_deps: dict[str, dict] = {}
        dep_sets: dict[str, set[str]] = {}
        for task in pending_tasks:
            task_id = str(task.get('id', '?'))
            for d in task.get('dependencies', []):
                dep_id = str(d.get('id', d) if isinstance(d, dict) else d)
                if status_map.get(dep_id) not in TERMINAL_STATUSES:
                    continue
                dep_task = tasks_by_id.get(dep_id)
                if dep_task is None and terminal_dep_records is not None:
                    dep_task = terminal_dep_records.get(dep_id)
                if dep_task is None:
                    # Conscious fail-OPEN (task 2692): an unreadable record's
                    # checks cannot be read, so the dep is not gated, rather
                    # than risk deadlocking a dependent whose dep record can
                    # never be fetched. _phase_backfill_terminal_dep_records
                    # logs a bounded WARNING on every such fetch failure.
                    continue
                if declared_checks(dep_task.get('metadata')).is_empty:
                    continue
                checked_deps[dep_id] = dep_task
                dep_sets.setdefault(task_id, set()).add(dep_id)
        deps_by_dependent = {task_id: tuple(dep_ids) for task_id, dep_ids in dep_sets.items()}

        if not checked_deps:
            return DeliveredCheckSweep()

        main_sha = await self._resolve_main_sha()
        if main_sha is None:
            return DeliveredCheckSweep()

        budget = self.config.delivered_checks.max_checks_per_tick
        used = 0
        # Forward-progress guarantee: the first dep this sweep actually
        # evaluates may exceed the budget on its own checks (see
        # _compute_delivered_check_cache). Sticky once consumed.
        first_dep_this_sweep = True
        digests: dict[str, str] = {}
        projection: dict[str, bool] = {}
        fail_details: dict[str, dict] = {}
        delivered_keys: list[tuple[str, str, str]] = []
        resolved: list[str] = []
        errored: list[ErroredDep] = []

        for dep_id, dep_task in checked_deps.items():
            # The descriptor digest is part of the cache key (task 2975), so
            # an operator's edit at a fixed main sha is a cache MISS.
            declared = declared_checks(dep_task.get('metadata'))
            checks = declared.checks
            descriptor_digest = _delivered_checks_descriptor_digest(list(checks))
            digests[dep_id] = descriptor_digest
            cache_key = (dep_id, main_sha, descriptor_digest)
            if not declared.unreadable and cache_key in self._delivered_check_cache:
                # Only DELIVERED is ever cached, so a hit is True, served with
                # no check re-run. The digest covers ``checks`` alone, so a
                # declaration with unreadable entries is never served from it.
                projection[dep_id] = self._delivered_check_cache[cache_key]
                resolved.append(dep_id)
                continue

            results: list[tuple[dict, DeliveredCheckResult]] = []
            over_budget = False
            # Only the first dep this sweep that runs a check gets the
            # guarantee. A wholly unreadable declaration runs none, so it
            # leaves the guarantee for the next dep.
            guaranteed_dep = first_dep_this_sweep and bool(checks)
            if guaranteed_dep:
                first_dep_this_sweep = False
            for check in checks:
                if used >= budget and not guaranteed_dep:
                    over_budget = True
                    break
                used += 1
                try:
                    result = await asyncio.wait_for(
                        run_delivered_check(
                            check, project_root=self._project_root, ref=main_sha
                        ),
                        timeout=self.config.delivered_checks.check_timeout_secs,
                    )
                except TimeoutError:
                    # Fail-safe (task 2583): a hung check maps to ERRORED, the
                    # same handling as a runner exception (row 7).
                    logger.warning(
                        'Delivered-check %r (dep %s) exceeded '
                        'check_timeout_secs=%s — treating as ERRORED (fail-safe)',
                        check.get('name'), dep_id,
                        self.config.delivered_checks.check_timeout_secs,
                    )
                    result = DeliveredCheckResult.ERRORED
                results.append((check, result))

            if over_budget:
                logger.debug(
                    'Delivered-check sweep: dep %s deferred — per-tick budget '
                    '(%d) exhausted before all %d checks ran',
                    dep_id, budget, len(checks),
                )
                continue

            if guaranteed_dep and len(checks) > budget:
                logger.warning(
                    'Delivered-check sweep: dep %s has %d checks, exceeding '
                    'max_checks_per_tick (%d) — ran all of them anyway to '
                    'guarantee per-tick forward progress since it was the '
                    'first uncached dep this sweep. Consider raising '
                    'delivered_checks.max_checks_per_tick.',
                    dep_id, len(checks), budget,
                )

            if not declared.unreadable and all(
                r is DeliveredCheckResult.DELIVERED for _c, r in results
            ):
                delivered_keys.append(cache_key)
                projection[dep_id] = True
                resolved.append(dep_id)
                continue

            failed = next(
                ((c, r) for c, r in results if r is DeliveredCheckResult.FAILED), None
            )
            if failed is not None:
                # Deliberately never cached (REFILE of task 2782/2783): a git
                # grep can transiently miss at the SAME sha, so FAILED re-runs
                # every sweep, letting it flip to DELIVERED without main
                # advancing. This sweep's projection still holds False.
                failed_check, _r = failed
                projection[dep_id] = False
                fail_details[dep_id] = {
                    'name': failed_check.get('name'),
                    'dep_id': dep_id,
                    'main_sha': main_sha,
                    'kind': failed_check.get('kind'),
                }
                resolved.append(dep_id)
                continue

            # At least one ERRORED and none FAILED: left unresolved (fail-safe
            # wait, retried next sweep with no backoff).
            errored.append(ErroredDep(
                dep_id,
                tuple(c.get('name') for c, r in results if r is DeliveredCheckResult.ERRORED),
                declared.unreadable,
            ))

        return DeliveredCheckSweep(
            main_sha=main_sha,
            checked_deps=checked_deps,
            deps_by_dependent=deps_by_dependent,
            digests=digests,
            projection=projection,
            fail_details=fail_details,
            delivered_keys=tuple(delivered_keys),
            resolved=tuple(resolved),
            errored=tuple(errored),
        )

    async def _apply_delivered_check_sweep(
        self, sweep: DeliveredCheckSweep, status_map: dict[str, str],
    ) -> dict[str, bool]:
        """The write part of :meth:`_compute_delivered_check_cache`; returns the projection.

        Prunes the cache to main's sha and each dep's current descriptor
        digest, caches what was DELIVERED, keeps the diagnostic error streak,
        and drives the hold/fail streaks and the grace-streak escalation.
        Pruning after evaluation changes no lookup: a pruned key never
        matches the current sha or digest.
        """
        main_sha = sweep.main_sha
        if main_sha is None:
            return {}

        if main_sha != self._delivered_check_sha:
            stale_keys = [k for k in self._delivered_check_cache if k[1] != main_sha]
            for key in stale_keys:
                del self._delivered_check_cache[key]
            self._delivered_check_sha = main_sha
        # One digest variant per (dep, sha): an earlier descriptor's entry
        # for the same sha goes (task 2975). Indexed per dep in one pass.
        keys_by_dep: dict[str, list[tuple[str, str, str]]] = {}
        for k in self._delivered_check_cache:
            keys_by_dep.setdefault(k[0], []).append(k)
        for dep_id, digest in sweep.digests.items():
            for k in keys_by_dep.get(dep_id, ()):
                if k[1] == main_sha and k[2] != digest:
                    del self._delivered_check_cache[k]
        for key in sweep.delivered_keys:
            self._delivered_check_cache[key] = True

        for dep_id in sweep.resolved:
            self._delivered_check_error_streak.pop(dep_id, None)
        for dep in sweep.errored:
            # Diagnostic only, separate from the hold streak (row 7): a
            # persistently errored check surfaces in the logs.
            error_streak = self._delivered_check_error_streak.get(dep.dep_id, 0) + 1
            self._delivered_check_error_streak[dep.dep_id] = error_streak
            error_log = (
                logger.warning
                if error_streak == _DELIVERED_CHECK_ERROR_LOG_THRESHOLD
                else logger.debug
            )
            error_log(
                'Delivered-check dep %s: at least one check has ERRORED for '
                '%d consecutive sweep(s) (checks=%r, not check descriptors=%r) '
                '— left uncached (fail-safe wait; no dispatch-gate event/streak '
                'per row 7). This may indicate a misconfigured check (bad '
                'regex/path, or a missing/non-executable script) or a '
                'malformed metadata.delivered_checks.',
                dep.dep_id, error_streak, list(dep.check_names), dep.unreadable,
            )

        # Hold-visibility + grace-streak escalation per dependent, from this
        # sweep's projection. Deliberately one failing dep at a time (the
        # first in order), mirroring _apply_external_dep_policy: a single
        # escalation already blocks the task.
        projection = sweep.projection
        for task_id, dep_ids in sweep.deps_by_dependent.items():
            failed_dep_id = next(
                (dep_id for dep_id in dep_ids if projection.get(dep_id) is False), None
            )
            if failed_dep_id is not None:
                fail_count = self._streak_delivered_fail.bump((task_id, failed_dep_id))
                grace_cycles = self.config.delivered_checks.grace_cycles
                if fail_count >= grace_cycles:
                    # Clear-then-fire, and no hold event for a task being
                    # escalated and blocked.
                    self._streak_delivered_fail.clear((task_id, failed_dep_id))
                    self._streak_delivered_hold.clear(task_id)
                    await self._fire_delivered_check_escalation(
                        task_id=task_id,
                        dep_id=failed_dep_id,
                        status_map=status_map,
                        checked_deps=sweep.checked_deps,
                        fail_detail_by_dep=sweep.fail_details,
                        main_sha=main_sha,
                    )
                else:
                    self._note_delivered_hold(
                        task_id, detail=sweep.fail_details.get(failed_dep_id)
                    )
            elif all(projection.get(dep_id) is True for dep_id in dep_ids):
                self._streak_delivered_hold.clear(task_id)
                for dep_id in dep_ids:
                    self._streak_delivered_fail.clear((task_id, dep_id))
            # else: a dep absent this sweep (errored/over-budget) — both
            # streaks untouched, no visibility spam (row 7).

        return dict(projection)

    async def _fire_delivered_check_escalation(
        self,
        *,
        task_id: str,
        dep_id: str,
        status_map: Mapping[str, str],
        checked_deps: Mapping[str, dict],
        fail_detail_by_dep: Mapping[str, dict],
        main_sha: str,
    ) -> None:
        """Fire the grace-streak born-at-L2 escalation for a delivered check
        that has FAILED for ``delivered_checks.grace_cycles`` consecutive
        sweep ticks (task 2583, epsilon).

        Looks up the failed check's full descriptor by name from the dep's
        ``metadata.delivered_checks`` (via *checked_deps*) so the rendered
        escalation can name the pattern/script/args/paths/expect that
        delta's minimal ``fail_detail_by_dep`` entry does not carry; falls
        back to that minimal entry if the descriptor can't be found
        (defensive only — the name comes from that same dep's own checks
        list, so this should not happen in practice). Renders via
        :func:`_build_delivered_check_escalation` and invokes
        ``self._callbacks.on_delivered_check_block`` if installed, wrapped
        in try/except so a callback failure can't abort the sweep; logs a
        WARNING when no callback is installed (bare-Scheduler unit tests).
        """
        detail = fail_detail_by_dep.get(dep_id) or {}
        check_name = detail.get('name')
        dep_task = checked_deps.get(dep_id) or {}
        checks = declared_checks(dep_task.get('metadata')).checks
        check = next((c for c in checks if c.get('name') == check_name), None)
        if check is None:
            check = {'name': check_name, 'kind': detail.get('kind')}
        dep_status = status_map.get(dep_id, 'unknown')
        owner = (
            derive_check_owner(
                dep_id=dep_id,
                dep_metadata=dep_task.get('metadata') or {},
                check_name=check_name,
            )
            if isinstance(check_name, str) and check_name
            else None
        )
        summary, esc_detail = _build_delivered_check_escalation(
            task_id=task_id,
            dep_id=dep_id,
            dep_status=dep_status,
            check=check,
            main_sha=main_sha,
        )
        if self._callbacks.on_delivered_check_block is not None:
            try:
                await self._callbacks.on_delivered_check_block(
                    task_id,
                    summary=summary,
                    detail=esc_detail,
                    category='dependency_capability',
                    check=check,
                    owner=owner,
                )
            except Exception:
                logger.warning(
                    'on_delivered_check_block callback raised for task %s — '
                    'grace-streak escalation may not have been filed',
                    task_id,
                    exc_info=True,
                )
        else:
            logger.warning(
                'Delivered-check grace-streak exhausted for task %s (dep %s, '
                'check %r) — no on_delivered_check_block callback installed',
                task_id, dep_id, check_name,
            )

    async def _apply_starvation_watchdog(self, ctx: TickContext) -> None:
        """Per-tick starvation watchdog over the dispatch-eligible candidates.

        Stamps every candidate's durable eligibility anchor, then classifies
        each candidate not yet escalated, or escalated with a lapsed watchdog
        pin (:meth:`_may_pin_again`), with the predicate in
        ``starvation_watchdog.py`` and delivers every finding whose task a
        live status read still shows ``pending`` (INV-3); a failed read
        delivers nothing, so the findings recur next tick.  A capped task
        waiting on a full cap is not re-delivered until a slot frees, and
        leaves the waiting cohort once it is a candidate that no longer fires
        a pinning gate (a hot-reload) or the watchdog is disabled.  Every pass
        ends by syncing the cap L1 with the cohort.  Called once per tick by
        ``_phase_starvation``, whose try/except keeps a watchdog failure from
        ever aborting the tick (PROPERTY 1).
        """
        now = self._wall_now()
        candidates = {str(t.get('id', '')): t for t in ctx.candidates}
        candidates.pop('', None)
        self._eligibility.observe(candidates, now)
        self._rehydrate_starvation_escalated()
        state = self._watchdog_state
        if not self.config.starvation_watchdog.enabled:
            state.drop_waiting(list(state.waiting()))
            self._sync_cap_l1(ctx)
            return
        free_slots = self.config.starvation_watchdog.auto_pin_max_concurrent - sum(
            1 for row in ctx.overrides.values()
            if row.pinned and row.source is OverrideSource.STARVATION_WATCHDOG
        )
        all_findings = self._starvation_findings(candidates, ctx.overrides, now)
        firing = {f.facts.task_id for f in all_findings if f.gate.pins}
        state.drop_waiting([
            tid for tid in state.waiting() if tid in candidates and tid not in firing
        ])
        findings = [
            f for f in all_findings
            if free_slots > 0 or not self._awaits_pin_slot(f, ctx.overrides)
        ]
        if findings:
            statuses, err = await self.get_statuses([f.facts.task_id for f in findings])
            if err is None:
                live = [f for f in findings if statuses.get(f.facts.task_id) == 'pending']
                await self._deliver_starvation_findings(ctx, live, free_slots, now)
            else:
                logger.warning(
                    'Starvation watchdog: live status read failed (%r); delivering '
                    'none of %d finding(s) this tick', err, len(findings),
                )
        self._sync_cap_l1(ctx)

    def _sync_cap_l1(self, ctx: TickContext) -> None:
        """Bring the auto-pin cap L1 in line with the waiting cohort (task 9636).

        The L1 is open only while the cohort is non-empty and alarming, and
        names that cohort; a tick with no lock held changes nothing, and
        ``starvation_cap.py`` holds the rule.  The task records are the
        tick's read at ``ctx.tasks_read_at``, and their claimant heartbeats
        are judged as of that instant
        (plans/scheduler-dispatch-scoring-and-lock-layer-prd.md C4 "Cap L1"
        *Liveness*).  Blockers, in-flight slots and held locks are read here
        with no await between them, so they are one snapshot of the lock
        state after the tick's live status read; each task's blockers are
        read once per pass.
        """
        if ctx.tasks_read_at is None:
            raise ValueError(
                'TickContext.tasks_read_at is unset: the cap L1 judges holder '
                'heartbeats as of the tick task read'
            )
        known: dict[str, tuple[Blocker, ...]] = {}

        def blockers_of(task_id: str) -> tuple[Blocker, ...]:
            if task_id not in known:
                task = ctx.tasks_by_id.get(task_id)
                known[task_id] = () if task is None else tuple(
                    self.lock_table.blockers(task_id, self._get_modules(task)),
                )
            return known[task_id]

        world = LockWorld(
            tasks=ctx.tasks_by_id,
            blockers_of=blockers_of,
            as_of=ctx.tasks_read_at,
            claimant_ttl=timedelta(seconds=self.config.claimant_liveness_ttl_secs),
            in_flight=frozenset(self._dispatched),
        )
        report = cap_report(
            self._watchdog_state.waiting(), world,
            cap=self.config.starvation_watchdog.auto_pin_max_concurrent,
            locks_held=bool(self.lock_table.snapshot_held_by_task()),
        )
        if report == self._last_cap_report:
            return
        if sync_cap_l1(self.escalation_queue, report, self._watchdog_state):
            self._last_cap_report = report

    def _starvation_findings(
        self,
        candidates: Mapping[str, dict[str, Any]],
        overrides: Mapping[str, OverrideRow],
        now: datetime,
    ) -> list[Finding]:
        """Classify every candidate not yet escalated or free to be pinned again; the predicate's firings.

        An escalated task free to be pinned again counts only on a pinning
        gate: its first escalation still speaks for anything else.
        """
        cfg = self.config.starvation_watchdog
        parks = self.lock_table.snapshot_parks()
        findings: list[Finding] = []
        for tid, task in candidates.items():
            escalated = self._streak_starvation.is_escalated(tid)
            if escalated and not self._may_pin_again(tid, overrides):
                continue
            facts = CandidateFacts(
                task_id=tid,
                eligible_age_secs=self._eligibility.age_secs(tid, now),
                skip_count=self._skip_count.get(tid, 0),
                lock_refusals=self._watchdog_state.refusals(tid),
                park_block=self._park_blocked(tid, parks, now),
            )
            gate = classify(facts, cfg)
            if gate is None or (escalated and not gate.pins):
                continue
            blockers = tuple(self.lock_table.blockers(tid, self._get_modules(task)))
            findings.append(Finding(facts, gate, blockers))
        return findings

    def _may_pin_again(self, task_id: str, overrides: Mapping[str, OverrideRow]) -> bool:
        """Whether *task_id*'s last watchdog pin lapsed unstarted and no override row stands for it."""
        pin = self._watchdog_state.pin(task_id)
        return pin is not None and pin.lapsed and task_id not in overrides

    def _awaits_pin_slot(self, finding: Finding, overrides: Mapping[str, OverrideRow]) -> bool:
        """Whether *finding* is an already-reported task's pin-gate firing that only a free watchdog pin slot can serve."""
        tid = finding.facts.task_id
        return finding.gate.pins and self._already_reported(tid) and tid not in overrides

    def _already_reported(self, task_id: str) -> bool:
        """Whether *task_id* waits in the cap cohort or is escalated: a cap turn-away of it has nothing new to say."""
        return (
            task_id in self._watchdog_state.waiting()
            or self._streak_starvation.is_escalated(task_id)
        )

    def _rehydrate_starvation_escalated(self) -> None:
        """Seed the escalated set, once per process, from open watchdog escalations.

        A restart then neither re-files an alarm a previous process left open
        nor leaves it unresolved: the ``'starvation'`` GC resolves it once its
        task leaves ``pending``.  A failed read retries on the next pass.
        """
        queue = self.escalation_queue
        if self._starvation_rehydrated or queue is None:
            return
        try:
            pending = queue.get_pending()
        except Exception:
            logger.warning(
                'Starvation watchdog: cannot read open escalations; retrying next pass',
                exc_info=True,
            )
            return
        for esc in pending:
            if esc.agent_role == STARVATION_WATCHDOG_ROLE and esc.task_id != AUTO_PIN_CAP_SENTINEL:
                self._mark_starvation_announced(esc.task_id)
        self._starvation_rehydrated = True

    async def _deliver_starvation_findings(
        self, ctx: TickContext, findings: list[Finding], free_slots: int, now: datetime,
    ) -> None:
        """Deliver this pass's findings in pin-slot order, auto-pinning within *free_slots*.

        A pin-gate finding the cap turns away files no escalation of its own:
        it is delivered once and joins the durable waiting cohort until a slot
        frees, and the cap L1 speaks for the cohort; one already reported
        delivers nothing.  A failure on one finding is logged and leaves it
        undelivered, to retry next tick (PROPERTY 1).
        """
        for finding in sorted(findings, key=self._pin_slot_order):
            tid = finding.facts.task_id
            row = ctx.overrides.get(tid)
            try:
                store = self._override_store
                if finding.gate.pins and store is not None:
                    outcome = self._starvation_pin(store, tid, row, now, slot_free=free_slots > 0)
                else:
                    disposition = None if finding.gate.pins else StarvationDisposition.ESCALATED_L1
                    outcome = PinOutcome.of_row(disposition, row)
                if row is None and outcome.auto_pinned:
                    free_slots -= 1
                capped = outcome.disposition is StarvationDisposition.CAP_REACHED
                if capped and self._already_reported(tid):
                    continue
                await self._deliver_starvation_finding(finding, outcome)
            except Exception:
                logger.warning(
                    'Starvation watchdog delivery for %s raised; retrying next tick',
                    tid, exc_info=True,
                )

    def _pin_slot_order(self, finding: Finding) -> tuple[bool, float, float]:
        """Never pinned first, then least recently pinned, then oldest first.

        No task is pinned again while a waiting task has not been pinned since
        it became ready (task 12331).
        """
        pin = self._watchdog_state.pin(finding.facts.task_id)
        pinned_at = 0.0 if pin is None else pin.pinned_at.timestamp()
        return (pin is not None, pinned_at, -finding.facts.eligible_age_secs)

    def _starvation_pin(
        self,
        store: OverrideStore,
        task_id: str,
        row: OverrideRow | None,
        now: datetime,
        *,
        slot_free: bool,
    ) -> PinOutcome:
        """Pin a pin-gate finding's task unless it has a row or the cap is full.

        An existing row is never written: an operator's row wins, and a row the
        watchdog already owns is reported as it stands.
        """
        if row is not None:
            owned = row.source is OverrideSource.STARVATION_WATCHDOG
            return PinOutcome.of_row(
                StarvationDisposition.AUTO_PINNED if owned
                else StarvationDisposition.OPERATOR_OVERRIDE,
                row,
            )
        if not slot_free:
            return PinOutcome(StarvationDisposition.CAP_REACHED)
        ttl_until = now + timedelta(seconds=self.config.starvation_watchdog.auto_pin_ttl_secs)
        pin_order = store.create_watchdog_pin(self._project_root, task_id, ttl_until=ttl_until)
        if pin_order is None:
            return PinOutcome(StarvationDisposition.OPERATOR_OVERRIDE)
        self._watchdog_state.note_pinned(task_id, now)
        return PinOutcome(
            StarvationDisposition.AUTO_PINNED,
            pin_order=pin_order,
            source=OverrideSource.STARVATION_WATCHDOG,
        )

    def _release_watchdog_pin(self, task_id: str) -> bool:
        """Delete *task_id*'s watchdog-owned pin, if any; never an operator row, never raises.

        Returns whether a pin was deleted.
        """
        if self._override_store is None:
            return False
        try:
            return self._override_store.release_watchdog_pin(self._project_root, task_id)
        except Exception:
            logger.warning(
                'Starvation watchdog: releasing the pin of %s raised', task_id, exc_info=True,
            )
            return False

    async def grant_main_health_fix_precedence(self, task_id: str) -> int | None:
        """Pin the main-health fix filer's *task_id* at the queue head; the rules are ``OverrideStore.pin_main_health_fix``'s."""
        if self._override_store is None:
            return None
        try:
            pin_order = await asyncio.to_thread(
                self._override_store.pin_main_health_fix, self._project_root, task_id,
            )
        except Exception:
            logger.warning(
                'Main-health fix precedence: pinning %s raised', task_id, exc_info=True,
            )
            return None
        if pin_order is None:
            logger.info(
                'Main-health fix precedence: an operator override for %s stands', task_id,
            )
        else:
            logger.info(
                'Main-health fix precedence: %s pinned at pin_order %d with reserve_now',
                task_id, pin_order,
            )
        return pin_order

    def _release_unpending_watchdog_pins(
        self, overrides: Mapping[str, OverrideRow], status_map: Mapping[str, str],
    ) -> list[str]:
        """Release the watchdog pin of every task no longer pending; the released ids.

        The one release for a task that leaves ``pending`` without dispatching,
        whether or not this process escalated it: a pin a previous process left
        would otherwise hold a cap slot until its TTL.
        """
        released: list[str] = []
        for tid, row in overrides.items():
            if is_unpending_watchdog_pin(row, status_map.get(tid)) and self._release_watchdog_pin(tid):
                released.append(tid)
        return released

    def _park_blocked(
        self, task_id: str, parks: Mapping[str, Mapping[str, Any]], now: datetime,
    ) -> ParkBlock | None:
        """The live holder *task_id*'s active park waits on, or None.

        *parks* is this pass's ``snapshot_parks()``.  The holder test is the
        lock table's own ``blocking_holders`` (INV-5).  An unreadable park age
        yields None: the gate refuses rather than guess, as ``park_age_secs``
        requires.
        """
        park = parks.get(task_id)
        if park is None:
            return None
        held = self.lock_table.blocking_holders(list(park['modules']), exclude_task=task_id)
        if not held:
            return None
        park_age = self.lock_table.park_age_secs(task_id, now=now)
        if park_age is None:
            return None
        module = min(held)
        return ParkBlock(
            blocking_holder=held[module][0], blocking_module=module, park_age_secs=park_age,
        )

    async def _deliver_starvation_finding(self, finding: Finding, outcome: PinOutcome) -> None:
        """Emit ``starvation_detected``, then file the task's escalation trail.

        A finding the cap turned away is not escalated: it joins the durable
        waiting cohort and is delivered again once a slot frees.  A task
        already escalated (one pinned again after its pin lapsed) files
        nothing more: its first escalation still stands.
        """
        facts, gate = finding.facts, finding.gate
        data: dict[str, Any] = {
            'gate': gate.value,
            'eligible_age_secs': facts.eligible_age_secs,
            'skip_count': facts.skip_count,
            'lock_refusals': facts.lock_refusals,
            'blockers': [b.as_payload() for b in finding.blockers],
            **outcome.as_payload(),
        }
        if facts.park_block is not None:
            data.update(asdict(facts.park_block))
        if self.event_store:
            self.event_store.emit(
                EventType.starvation_detected, task_id=facts.task_id, data=data,
            )
        if outcome.disposition is StarvationDisposition.CAP_REACHED:
            self._watchdog_state.wait(facts.task_id, gate)
            return
        self._watchdog_state.drop_waiting([facts.task_id])
        if self._streak_starvation.is_escalated(facts.task_id):
            return
        if self._callbacks.on_starvation_warn is not None:
            summary, detail = escalation_text(
                facts, gate, self.config.starvation_watchdog, finding.blockers,
            )
            await self._callbacks.on_starvation_warn(
                facts.task_id, summary=summary, detail=detail, level=gate.escalation_level,
            )
        self._mark_starvation_announced(facts.task_id)

    def _mark_starvation_announced(self, task_id: str) -> None:
        """Record that *task_id*'s watchdog escalation is filed, durably, so no process re-files it."""
        self._streak_starvation.mark_escalated(task_id)
        self._watchdog_state.announce(task_id)

    def _forget_starvation_inputs(self, status_map: Mapping[str, str]) -> None:
        """Drop the eligibility anchor and every watchdog fact of each task no longer pending.

        Covers terminal tasks and tasks absent from this tick's active fetch as
        well as live non-pending ones.  A pending task that merely sat out a
        tick (cooldown, PSI hold) keeps them, so its age is never reset by a gap.
        """
        tracked = self._eligibility.task_ids() | self._watchdog_state.task_ids()
        gone = [tid for tid in tracked if status_map.get(tid) != 'pending']
        self._eligibility.forget(gone)
        self._watchdog_state.forget(gone)

    async def _drop_finished_first_eligible(self, ctx: TickContext) -> None:
        """One status read for the stamped tasks this tick's active fetch left out.

        A stamp is dropped only on a ``done`` or ``cancelled`` answer; a failed
        read, a missing answer or any other status keeps it.
        """
        absent = sorted(self._eligibility.first_eligible_ids() - ctx.tasks_by_id.keys())
        if not absent:
            return
        statuses, err = await self.get_statuses(absent)
        if err is not None:
            logger.warning(
                'first_eligible cleanup: status read for %d stamped task(s) failed '
                '(%s); keeping their stamps until the next tick', len(absent), err,
            )
            return
        self._eligibility.drop_first_eligible(
            [tid for tid in absent if statuses.get(tid) in TERMINAL_STATUSES],
        )

    async def _settle_starvation_on_dispatch(self, task_id: str) -> None:
        """Close *task_id*'s watchdog state now that it is dispatching.

        Resolves its open watchdog escalation, if any, and forgets its
        eligibility anchor and every watchdog fact: a later return to ``pending``
        starts a fresh eligibility age.  Releases its watchdog pin whether or
        not this process escalated it, so a pin a previous process left is
        released too.  Called at BOTH dispatch sites, each
        of which wraps it so a failure can NEVER abort a dispatch (PROPERTY 1).
        """
        self._eligibility.forget([task_id])
        self._watchdog_state.forget([task_id])
        self._release_watchdog_pin(task_id)
        in_escalated = self._streak_starvation.is_escalated(task_id)
        if in_escalated and self._callbacks.on_starvation_resolve is not None:
            await self._callbacks.on_starvation_resolve(task_id)
        self._streak_starvation.clear(task_id)

    async def _starvation_gc_resolve(self, tid: str) -> None:
        """``on_gc`` callback for the ``'starvation'`` StreakRegistry entry.

        Bridges the registry's generic GC-sweep resolve hook to the
        Harness-installed ``_on_starvation_resolve`` callback (task 2124).
        A no-op when no callback is installed (bare-Scheduler unit tests).
        ``StreakRegistry.gc`` already wraps this call in try/except, so no
        additional fail-safety is needed here.  The task's watchdog pin is
        released by ``_release_unpending_watchdog_pins``.
        """
        if self._callbacks.on_starvation_resolve is not None:
            await self._callbacks.on_starvation_resolve(tid)

    async def _apply_warm_base_hard_down_watchdog(self) -> None:
        """Host-scoped warm-lane CoW base health latch (task 2061).

        Called at the TOP of ``acquire_next`` — before any task/candidate
        work — via an injected async probe (``_warm_base_health_probe``)
        because the scheduler is deliberately warm-lane-agnostic and cannot
        import git_ops directly; this mirrors the ``_on_starvation_warn``
        injected-callback pattern.  Unlike the starvation watchdog (per-task,
        keyed by the candidate list), this is a SINGLETON latch: there is
        exactly one warm-lane seed base per host, so there is exactly one
        signal, one window, one L2.

        Probe contract: returns one of ``'ok'`` | ``'absent'`` |
        ``'indeterminate'`` (the ``.value`` of ``git_ops.WarmBaseHealth``,
        resolved by the Harness-installed probe).  ``'indeterminate'`` (or any
        unrecognised value) is fail-safe HOLD — it neither engages, clears,
        nor promotes the latch, so a transient stat/readlink hiccup never
        masquerades as a genuine outage.

        State machine:
          - health == 'ok' and latched → resolve: clear all three latch
            fields FIRST, then best-effort fire the resolve callback
            (try/except-wrapped) — same ordering as the disabled/probe-None
            branch below, so dispatch is guaranteed to resume even if the
            resolve callback raises (reviewer_comprehensive
            robustness_state_machine, task 2061 amendment pass).  This is
            the natural clear when ``GitOps.refresh_warm_base``
            (git_ops.py ~1659) rebuilds the base.
          - health != 'absent' (ok-while-unlatched, or indeterminate) → no-op.
          - health == 'absent' and not latched → engage: stamp
            ``_warm_base_hard_down_since = now``, fire ONE warn notice.
          - health == 'absent' and latched and not yet L2-promoted and
            ``now - since >= cfg.l2_window_secs`` → promote ONE L2 (still-
            absent past the bounded remediation window is, by construction,
            the definition of a stuck reify reseed ladder).

        Any exception from the probe is caught here (fail-safe hold); any
        exception from a callback propagates to the caller's try/except
        (mirrors the starvation watchdog's call-site wrapping) so a
        watchdog/callback failure can never abort a tick or gate dispatch.

        Disabled / probe-not-installed early-return: ``warm_base_hard_down.
        enabled`` is a green-tier hot-reloadable field (config.py:2595), and
        the ``acquire_next`` host-wide halt (``if self._warm_base_hard_down:
        return None``, ~3287) is deliberately NOT gated on ``cfg.enabled`` —
        so if this early-return left an already-engaged latch intact, an
        operator disabling the watchdog mid-incident to escape it would
        instead permanently wedge ALL dispatch host-wide (the only other
        reset lives in the ``health == 'ok'`` branch above, which becomes
        unreachable once the probe is no longer consulted).  So when the
        latch is engaged, this branch RELEASES it — clearing all three latch
        fields first (guaranteeing dispatch resumes even if the resolve
        callback below raises), then best-effort firing ``_on_warm_base_
        resolve`` (try/except-wrapped) to clear any open notice/L2
        escalations.  When the latch is NOT engaged, this stays a pure
        no-op — no resolve is fired for an incident that never happened.
        """
        cfg = self.config.warm_base_hard_down

        if not cfg.enabled or self._callbacks.warm_base_health_probe is None:
            if self._warm_base_hard_down:
                self._warm_base_hard_down = False
                self._warm_base_hard_down_since = None
                self._warm_base_l2_promoted = False
                if self._callbacks.on_warm_base_resolve is not None:
                    try:
                        await self._callbacks.on_warm_base_resolve()
                    except Exception:
                        logger.warning(
                            'warm-base resolve on watchdog-disable raised',
                            exc_info=True,
                        )
            return

        try:
            health = await self._callbacks.warm_base_health_probe()
        except Exception:
            logger.warning(
                'warm-base hard-down probe raised — holding current latch state',
                exc_info=True,
            )
            return

        now = self._time_source()

        if health == 'ok':
            if self._warm_base_hard_down:
                # Clear the latch FIRST — mirrors the disabled/probe-None
                # branch above — so dispatch is guaranteed to resume even if
                # the resolve callback raises (reviewer_comprehensive
                # robustness_state_machine, task 2061 amendment pass).
                self._warm_base_hard_down = False
                self._warm_base_hard_down_since = None
                self._warm_base_l2_promoted = False
                if self._callbacks.on_warm_base_resolve is not None:
                    try:
                        await self._callbacks.on_warm_base_resolve()
                    except Exception:
                        logger.warning(
                            'warm-base resolve on probe-recovery raised',
                            exc_info=True,
                        )
            return

        if health != 'absent':
            # 'indeterminate' or any unrecognised value — fail-safe hold.
            return

        if not self._warm_base_hard_down:
            self._warm_base_hard_down = True
            self._warm_base_hard_down_since = now
            self._warm_base_l2_promoted = False
            if self._callbacks.on_warm_base_warn is not None:
                summary = (
                    'WARM_BASE_HARD_DOWN: warm-lane CoW seed base is absent — '
                    'halting dispatch host-wide (fail-open) until it is restored'
                )
                detail = (
                    'GitOps._warm_lane_base_resolvable() reported ABSENT: the '
                    'configured warm_lane_base_target_dir (or its resolved D8 '
                    'gen-dir symlink target) is missing or empty.  Dispatch is '
                    'halted host-wide until the base is restored — pending '
                    'tasks remain pending, in-flight warm-lane acquires requeue '
                    'via WarmLanePoolHardDown.  Run '
                    'reify/scripts/ensure-warm-base.sh to rebuild the base; '
                    'this should auto-clear within seconds.  A single L2 '
                    f'escalation follows if still absent after '
                    f'{cfg.l2_window_secs:.0f}s.'
                )
                await self._callbacks.on_warm_base_warn(summary=summary, detail=detail)
            return

        # Already latched & absent — check for L2 promotion (stuck past window).
        if (
            not self._warm_base_l2_promoted
            and self._warm_base_hard_down_since is not None
            and (now - self._warm_base_hard_down_since) >= cfg.l2_window_secs
        ):
            self._warm_base_l2_promoted = True
            if self._callbacks.on_warm_base_promote_l2 is not None:
                summary = (
                    'WARM_BASE_HARD_DOWN: still absent after '
                    f'{cfg.l2_window_secs:.0f}s — remediation appears stuck'
                )
                detail = (
                    'The warm-lane CoW seed base has been ABSENT continuously '
                    f'for at least {cfg.l2_window_secs:.0f}s with no auto-'
                    'clear, which indicates the reify reseed/build ladder is '
                    'stuck (a healthy ladder would have advanced the base and '
                    'cleared this latch via refresh_warm_base already).  '
                    'Human investigation required.'
                )
                await self._callbacks.on_warm_base_promote_l2(summary=summary, detail=detail)

    async def update_task(
        self,
        task_id: str,
        metadata: str | dict,
        *,
        append: bool = False,
        metadata_mode: str | None = None,
    ) -> bool:
        """Update task metadata via fused-memory. Returns True on success.

        Parameters
        ----------
        task_id:
            The task whose metadata should be updated.
        metadata:
            New metadata as a dict or pre-serialised JSON string.
        metadata_mode:
            Explicit merge mode forwarded to fused-memory (#1827 contract).
            ``'merge'`` (default): shallow last-write-wins — omitted keys are
            preserved, supplied keys overwrite wholesale.  This is the #4271
            fix: no-append callers (prd-tagger, module-tagger, auto-eval
            back-link) now preserve sibling keys like _causation_id and
            memory_hints instead of silently clobbering them.  Passing
            ``'merge'`` together with ``append=True`` is a contradiction and
            raises :class:`ValueError` — see the ``append`` parameter below.
            ``'additive'``: recursive list-union, dict-recursive, scalar
            OLD-wins.  Use for list-growth writes (e.g. dry_run_proposals).
            ``'replace'``: whole-blob overwrite, delete-by-omission.  Also
            the sanctioned repair path if a task's persisted metadata is
            corrupt (non-dict): under ``'merge'`` or ``'additive'``, the
            backend will raise the corrupt-blob guard rather than silently
            overwriting, so a corrupted blob requires an explicit
            ``metadata_mode='replace'`` call to repair.
        append:
            Legacy shorthand kept for back-compat.  Resolved to
            ``'additive'`` when ``True``.  Precedence: ``metadata_mode`` >
            ``append`` > merge, with ONE carve-out: ``metadata_mode='merge'``
            alongside ``append=True`` is **rejected** as a contradiction
            rather than silently letting 'merge' win (see Raises).  The other
            explicit/append combinations are honored unchanged —
            ``('replace', True)`` stays 'replace' (the sanctioned destructive
            co-signal) and ``('additive', True)`` stays 'additive' (both
            signals agree).

        Raises
        ------
        ValueError
            If ``metadata_mode='merge'`` is passed alongside a truthy
            ``append`` — see ``_reject_contradictory_metadata_mode``.
        """
        # The contradictory-pair guard has to live HERE, client-side, and not be
        # delegated downwards: because 'append' is deliberately never forwarded
        # on the wire (see below), the pair can never reach the backend's
        # _resolve_metadata_mode, so without this check every orchestrator
        # caller would be permanently exempt from any backend-side rejection of
        # it.  The condition and its message live in the module-level
        # ``_reject_contradictory_metadata_mode`` (which carries the full
        # rationale, the one-cell-narrowness carve-outs, and why the *append*
        # test is truthiness rather than ``is True``) so the FakeMetadataBackend
        # test double can call the SAME function instead of restating it and
        # drifting.
        _reject_contradictory_metadata_mode(metadata_mode, append)
        # Resolve mode: explicit metadata_mode wins; append=True → additive;
        # default → merge (the #4271 fix — NOT replace).
        # NEVER forward 'append' on the wire: append=False resolves to REPLACE
        # on the backend, which would re-introduce the sibling-clobber bug.
        mode = metadata_mode if metadata_mode is not None else (
            'additive' if append else 'merge'
        )
        # fused-memory update_task expects metadata as a JSON string
        if isinstance(metadata, dict):
            metadata = json.dumps(metadata)
        arguments: dict = {
            'id': task_id,
            'metadata': metadata,
            'project_root': self._project_root,
            'metadata_mode': mode,
        }
        try:
            result = await self.dispatch_tool(
                'update_task',
                arguments,
                timeout=15,
            )
            # MCP tool errors return in the response body, not as exceptions
            content = result.get('result', result) if isinstance(result, dict) else result
            if isinstance(content, dict) and (text := tool_error_text(content)) is not None:
                logger.error(f'Failed to update task {task_id}: {text}')
                return False
            # Structured rejections (e.g. LockCharterViolation, ValidationError)
            # come back with rejection fields nested under result['structuredContent']
            # (or, as a fallback, in a JSON text content block).  On the production
            # HTTP/mcp_call wire path, content = result['result'] is the CallToolResult
            # dict, so content.get('error_type') is always None — the fields are one
            # level deeper.  Delegate to extract_structured_rejection(result) which
            # correctly unwraps both shapes (mirrors set_task_status at :1608).
            if (rej := extract_structured_rejection(result)) is not None:
                logger.error('Failed to update task %s: rejected %r', task_id, rej)
                return False
            return True
        except Exception as e:
            logger.exception(
                'Failed to update task %s: %s: %s',
                task_id, type(e).__name__, e,
            )
            return False

    def _deps_satisfied(
        self,
        task: dict,
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict] | None = None,
        *,
        external_status_cache: dict[str, str] | None = None,
        external_resolver_failed: bool = False,
        delivered_check_cache: dict[str, bool] | None = None,
        terminal_dep_records: dict[str, dict] | None = None,
        deferred_terminal_deps: Collection[str] = frozenset(),
        set_aside: str | None = None,
    ) -> bool:
        """The boolean view of ``dependency_verdict.py::deps_verdict``: True iff SATISFIED.

        Dispatch reads this view, so an UNKNOWN dependency waits exactly as an
        UNSATISFIED one does.  With *set_aside*, a waiting predecessor, True iff
        it is the one unfinished dependency (``DepsVerdict.waiting_on``).
        """
        verdict = deps_verdict(
            task, status_map, tasks_by_id,
            external_status_cache=external_status_cache,
            external_resolver_failed=external_resolver_failed,
            delivered_check_cache=delivered_check_cache,
            terminal_dep_records=terminal_dep_records,
            deferred_terminal_deps=deferred_terminal_deps,
            waiting_predecessors=frozenset() if set_aside is None else frozenset({set_aside}),
        )
        if set_aside is None:
            return verdict.satisfied
        return verdict.waiting_predecessor == set_aside

    def _dispatch_cooldown_signal(self, task: dict) -> str | None:
        """Return the signal label if *task* carries a dispatch-cooldown signal.

        Signals (OR semantics — any one arms the gate):
        - ``recon_reset_count > 1``: task has been reset by reconciliation
          more than once (first reset is still allowed to dispatch).
        - ``steward_clear_at``: truthy value → steward stash-pop resolution.
        - ``recon_stage2_blocked_at``: truthy value → stage-2 block.
        - ``reopen_reason`` containing the substring ``'steward'`` (case-insensitive).

        Returns the matched signal label (for log messages), or ``None`` if no
        signal is present.  Used both by :meth:`_dispatch_cooldown_active` and
        at the dispatch site to guard ``_last_dispatch_at`` arming.
        """
        metadata = task.get('metadata') or {}

        # recon_reset_count > 1 (strict — first reset is allowed).
        # float() is used for type flexibility; bool values collapse to 1.0/0.0
        # (True → gate NOT armed, False → 0.0 → gate NOT armed), which is the
        # safe default. Non-finite floats compare > 1 as False, also safe.
        recon_count = metadata.get('recon_reset_count', 0)
        try:
            recon_count = float(recon_count)
        except (TypeError, ValueError):
            recon_count = 0
        if recon_count > 1:
            return 'recon_reset_count'

        # steward_clear_at: any truthy value
        if metadata.get('steward_clear_at'):
            return 'steward_clear_at'

        # recon_stage2_blocked_at: any truthy value
        if metadata.get('recon_stage2_blocked_at'):
            return 'recon_stage2_blocked_at'

        # reopen_reason containing 'steward' (case-insensitive — field is
        # human-authored prose and future producers may use different casing).
        # Non-string values (e.g. a dict from a malformed producer) are treated
        # as no-signal rather than str()-coerced: a repr containing the substring
        # 'steward' (e.g. {'steward_unblock_failure': True}) would be an
        # accidental false positive under str() coercion.
        reopen_reason = metadata.get('reopen_reason') or ''
        if isinstance(reopen_reason, str) and 'steward' in reopen_reason.lower():
            return 'reopen_reason'

        return None

    def _dispatch_cooldown_active(
        self, tid: str, signal: str | None
    ) -> bool:
        """Return ``True`` when the per-task dispatch cooldown gate is active.

        The gate is active when ALL of:
        1. The task has a prior dispatch recorded in ``_last_dispatch_at``.
        2. The elapsed time since that dispatch is less than
           ``config.dispatch_cooldown_secs`` (strict less-than).
        3. ``signal`` is non-``None`` — the task carries a reset/steward signal
           indicating it was just touched by reconciliation or the steward.

        ``signal`` must be precomputed by the caller via
        :meth:`_dispatch_cooldown_signal` before calling this method.  The
        caller owns signal evaluation; this method owns only the time-window
        check and the ``_last_dispatch_at`` expiry sweep.

        **Timing note**: ``_last_dispatch_at`` is only armed when the *dispatch
        itself* is signal-bearing (see :meth:`acquire_next`).  A steward signal
        that arrives *after* a signal-free dispatch will not retroactively
        suppress re-dispatch within the prior dispatch window — the gate only
        guards against rapid re-dispatch of tasks that were *already* flagged
        at the moment they were first picked up.
        """
        last_dispatch = self._last_dispatch_at.get(tid)
        if last_dispatch is None:
            return False
        elapsed = self._time_source() - last_dispatch
        if elapsed >= self.config.dispatch_cooldown_secs:
            # Entry is past the window and no longer affects behaviour — drop it
            # to keep the dict bounded for tasks that remain visible past the
            # window.  Tasks deleted via remove_task before their window elapses
            # leave an orphan entry until the window expires naturally; this is
            # an acceptable trade-off (bounded by dispatch_cooldown_secs).
            self._last_dispatch_at.pop(tid, None)
            return False

        return signal is not None

    def _gc_expired_cooldowns(self) -> None:
        """Sweep ``self._requeue_until`` and remove entries whose deadline has
        passed.

        Called once per tick from :meth:`acquire_next` (alongside the other
        per-tick GC sweeps) so that :meth:`_eligible_for_dispatch` can remain a
        pure, side-effect-free predicate.  An entry is expired when
        ``self._time_source() >= deadline`` — i.e. the same boundary semantics
        used by the eligibility check (``time_source() < deadline`` means *still
        cooling*).  Iterates over a snapshot of the dict so removal during
        iteration is safe.
        """
        now = self._time_source()
        for tid, deadline in list(self._requeue_until.items()):
            if deadline <= now:
                del self._requeue_until[tid]
                # Keep the snapshot meta in lockstep (task 3317) so a
                # `requeue_cooldowns` entry can never outlive its deadline.
                # `.pop(..., None)` because a deadline can be injected
                # directly (tests) with no meta entry behind it.
                self._requeue_cooldown_meta.pop(tid, None)

    def _deferred_watch_gated(self, task: dict) -> bool:
        """Return True when *task* must be withheld from dispatch as a
        deferred-watch item (task 2234).

        ``metadata.trigger`` is human-readable prose describing an upstream
        reactivation condition (e.g. "graphiti-core upstream release
        correcting per-node-pair over-invalidation") and is never parsed or
        evaluated here — the scheduler cannot judge prose. Instead, "trigger
        met" is defined operationally as an explicit operator action, one of:

        - setting ``metadata.trigger_met`` to a truthy value (bool ``True``
          or a timestamp string), reactivating dispatch while leaving
          ``deferred_watch`` in place as durable provenance that this was a
          watch item; or
        - clearing/removing ``metadata.deferred_watch`` entirely, a hard
          manual un-defer.

        Plain truthiness is used throughout (matching the codebase's existing
        metadata-flag convention) so bool ``True``, ``1``, and non-empty
        timestamp strings all count as "set".

        Operator footgun: truthiness here is Python's, not English's.
        ``metadata.deferred_watch = "false"`` is a non-empty string and is
        therefore truthy — it still gates the task. Conversely
        ``metadata.trigger_met = ""`` is falsy and will NOT reactivate
        dispatch. To un-defer, either clear ``deferred_watch`` (set it to
        bool ``False`` or remove the key) or set ``trigger_met`` to a
        genuinely truthy value such as bool ``True`` or a non-empty
        timestamp string.
        """
        metadata = task.get('metadata') or {}
        return bool(metadata.get('deferred_watch')) and not metadata.get('trigger_met')

    def _note_milestone_malformed(
        self, task_id: str, cause: str, msg: str, *args: Any, **kwargs: Any
    ) -> None:
        """Emit a fail-safe-withhold WARNING for a malformed milestone at
        most once per (task_id, cause) — suppress repeats of the SAME cause
        on every subsequent call (task 2335 β amendment: reviewer_comprehensive
        observability finding).

        :meth:`_milestone_time_gated` is invoked from :meth:`_eligible_for_dispatch`
        for every candidate, every tick, in both the scored and pin dispatch
        loops, for as long as the task stays pending — so a permanently
        broken ``metadata.milestone`` would otherwise log the identical
        WARNING forever, burying the one-time signal in noise.

        Backed by :class:`~orchestrator.streaks.StreakCounter`'s
        cause-change-reset ``touch()`` (mirrors :meth:`_note_external_hold`):
        the streak resets to 1 — and this logs again — the moment *cause*
        changes, e.g. an operator edits ``metadata.milestone`` to a new
        (still malformed) value.  Registered with ``self._streak_registry``
        so it is GC'd for free alongside every other streak counter; no
        unbounded growth from tasks that are fixed or go terminal.

        This helper is the ONLY place :meth:`_milestone_time_gated` mutates
        instance state; its own return value stays a pure, deterministic
        function of ``(task, now_wall)`` — the dedup here is an
        observability side-channel, not a dispatch-affecting side effect.
        """
        if self._streak_milestone_malformed.touch(task_id, cause=cause) == 1:
            logger.warning(msg, *args, **kwargs)

    def _milestone_time_gated(self, task: dict, now_wall: datetime) -> bool:
        """Return True when *task* must be withheld from dispatch by its
        ``metadata.milestone`` time gate (task 2335 β).

        Pure predicate — sibling to :meth:`_deferred_watch_gated`.  The rule
        itself lives in :meth:`shared.task_metadata.Milestone.fired`; this
        method only parses the raw ``metadata.milestone`` dict into a
        ``Milestone``, hands it the frozen-once
        ``metadata.milestone_deps_satisfied_at`` anchor (stamped by
        :meth:`_stamp_milestone_deps_satisfied`) and *now_wall*, and maps the
        outcome onto a withhold decision.

        No ``metadata.milestone`` (missing/falsy) → not gated (``False``).
        A delayed milestone whose anchor is still unset is withheld without a
        warning (it is simply not due yet).  Anything malformed — a non-dict
        milestone, a spec ``Milestone`` rejects, a non-string or unparseable
        anchor, an anchor + ``after_secs`` deadline that cannot be
        represented — fails safe: withhold (``True``) plus a WARNING deduped per
        (task_id, malformed value) by :meth:`_note_milestone_malformed`.
        That WARNING is a malformed spec's only route to human attention.
        """
        metadata = task.get('metadata') or {}
        raw = metadata.get('milestone')
        if not raw:
            return False
        task_id = str(task.get('id', '?'))
        if not isinstance(raw, dict):
            self._note_milestone_malformed(
                task_id, f'not-a-dict:{raw!r}',
                'Task %s: metadata.milestone is not a dict (%r) — fail-safe '
                'withhold (this task will remain pending indefinitely until '
                'metadata.milestone is corrected)',
                task_id, raw,
            )
            return True

        anchor = metadata.get('milestone_deps_satisfied_at')
        try:
            return not Milestone.model_validate(raw).fired(anchor, now_wall)
        except ValueError:
            self._note_milestone_malformed(
                task_id, f'invalid:{raw!r}:{anchor!r}',
                'Task %s: malformed metadata.milestone %r — fail-safe withhold '
                '(this task will remain pending indefinitely until '
                'metadata.milestone is corrected)',
                task_id, raw,
                exc_info=True,
            )
            return True

    async def _stamp_milestone_deps_satisfied(
        self,
        tasks: list[dict],
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict] | None = None,
        *,
        external_status_cache: dict[str, str] | None = None,
        external_resolver_failed: bool = False,
        terminal_dep_records: dict[str, dict] | None = None,
        deferred_terminal_deps: Collection[str] = frozenset(),
    ) -> None:
        """Per-tick sweep: stamp the frozen-once ``milestone_deps_satisfied_at``
        wall-clock anchor for pending 'delayed' milestone tasks (task 2335 β).

        Mirrors :meth:`_gc_expired_cooldowns` — a side-effecting per-tick sweep
        called once from :meth:`acquire_next` so that :meth:`_milestone_time_gated`
        / :meth:`_eligible_for_dispatch` remain pure, side-effect-free predicates.

        For every task with ``status == 'pending'`` and a dict
        ``metadata.milestone`` whose ``mode == 'delayed'`` that does NOT
        already carry a truthy ``metadata.milestone_deps_satisfied_at``: if
        :meth:`_deps_satisfied` holds — forwarding *external_status_cache* /
        *external_resolver_failed* / *terminal_dep_records* so the anchor
        reflects the SAME local+external+scheduled-deploy dependency
        evaluation dispatch uses (PRD § 2 gap 2) —
        stamp ``self._wall_now().isoformat()`` via
        ``update_task(..., metadata_mode='merge')`` so sibling metadata keys
        are preserved.

        Frozen-once: a task that already has the anchor is never revisited.
        Persists only via ``update_task`` — the in-tick *tasks* / *tasks_by_id*
        snapshot is never mutated, so the anchor only becomes visible on the
        next tick's ``get_tasks``. This is safe because a delayed milestone
        with ``after_secs > 0`` can never fire the same tick its anchor is
        stamped (:meth:`_milestone_time_gated` would still return ``True``
        for ``now_wall < anchor + after_secs``).

        Defensive: each task's stamp attempt is wrapped so a single failure
        (a malformed milestone, an ``update_task`` exception) never aborts
        the sweep for the remaining tasks.

        Efficiency note (task 2335 β amendment: reviewer_comprehensive
        efficiency finding): ``update_task`` is awaited sequentially inside
        this loop, one MCP round-trip per newly-satisfied delayed-milestone
        task. In the common case at most one task transitions per tick, so
        this is negligible. If milestone task volume ever makes this hot,
        the eligible task ids could be collected first and their
        ``update_task`` stamps issued concurrently (e.g. ``asyncio.gather``
        with the same per-task exception isolation preserved) — not done
        here since it is speculative optimization with no current evidence
        of a hot path.
        """
        for task in tasks:
            try:
                if task.get('status') != 'pending':
                    continue
                metadata = task.get('metadata') or {}
                milestone = metadata.get('milestone')
                if not isinstance(milestone, dict) or milestone.get('mode') != 'delayed':
                    continue
                if metadata.get('milestone_deps_satisfied_at'):
                    continue
                tid = str(task.get('id', ''))
                if not tid:
                    continue
                if not self._deps_satisfied(
                    task, status_map, tasks_by_id,
                    external_status_cache=external_status_cache,
                    external_resolver_failed=external_resolver_failed,
                    terminal_dep_records=terminal_dep_records,
                    deferred_terminal_deps=deferred_terminal_deps,
                ):
                    continue
                await self.update_task(
                    tid,
                    {'milestone_deps_satisfied_at': self._wall_now().isoformat()},
                    metadata_mode='merge',
                )
            except Exception:
                logger.warning(
                    'Task %s: milestone deps-satisfied stamp sweep failed',
                    task.get('id', '?'),
                    exc_info=True,
                )

    def _eligible_for_dispatch(
        self,
        task: dict,
        tid: str,
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict] | None = None,
        *,
        external_status_cache: dict[str, str] | None = None,
        external_resolver_failed: bool = False,
        delivered_check_cache: dict[str, bool] | None = None,
        terminal_dep_records: dict[str, dict] | None = None,
        deferred_terminal_deps: Collection[str] = frozenset(),
        set_aside: str | None = None,
    ) -> tuple[bool, str | None]:
        """Whether *task* is a dispatch candidate, with its cooldown signal: :meth:`_dispatch_eligibility`."""
        verdict = self._dispatch_eligibility(
            task, tid, status_map, tasks_by_id,
            external_status_cache=external_status_cache,
            external_resolver_failed=external_resolver_failed,
            delivered_check_cache=delivered_check_cache,
            terminal_dep_records=terminal_dep_records,
            deferred_terminal_deps=deferred_terminal_deps,
            set_aside=set_aside,
        )
        return verdict.eligible, verdict.signal

    def _dispatch_eligibility(
        self,
        task: dict,
        tid: str,
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict] | None = None,
        *,
        external_status_cache: dict[str, str] | None = None,
        external_resolver_failed: bool = False,
        delivered_check_cache: dict[str, bool] | None = None,
        terminal_dep_records: dict[str, dict] | None = None,
        deferred_terminal_deps: Collection[str] = frozenset(),
        set_aside: str | None = None,
    ) -> DispatchEligibility:
        """Whether *task* is a dispatch candidate: not started, through :meth:`_passes_dispatch_gates`, and not held by the allowance reserve.

        Consolidates the duplicate gate logic that previously existed in both
        the scored-candidate loop and the pin-dispatch loop.  A single source
        of truth ensures that future gate additions (e.g. a new suppression
        signal) apply to every dispatch path automatically.

        The reserve hold (:meth:`reserve_hold`) is the last gate, asked only of
        a task every other gate passed, so a hold names a task that would
        otherwise have been a candidate. A pure predicate: the tick's callers
        record the hold.
        """
        if tid in self._dispatched:
            return DispatchEligibility(False, None)
        eligible, signal = self._passes_dispatch_gates(
            task, tid, status_map, tasks_by_id,
            external_status_cache=external_status_cache,
            external_resolver_failed=external_resolver_failed,
            delivered_check_cache=delivered_check_cache,
            terminal_dep_records=terminal_dep_records,
            deferred_terminal_deps=deferred_terminal_deps,
            set_aside=set_aside,
        )
        if not eligible:
            return DispatchEligibility(False, signal)
        hold = self.reserve_hold(tid, task)
        if hold is not None:
            return DispatchEligibility(False, None, hold)
        return DispatchEligibility(True, signal)

    def reserve_hold(self, task_id: str, task: dict) -> ReserveHold | None:
        """The allowance reserve's hold on starting *task_id* now, or None (task 10431).

        The task's class is :meth:`dispatch_work_class`; the harness asks
        again with the run slot in hand.
        """
        query = self._callbacks.allowance_reserve_refusal
        if query is None:
            return None
        return reserve_hold(query, self.dispatch_work_class(task_id, task))

    def dispatch_work_class(self, task_id: str, task: dict) -> WorkClass:
        """*task_id*'s class as the reserve judges starting it: at the tier this scheduler last computed (:meth:`task_priority`)."""
        return dispatch_work_class(
            project_id=self.config.fused_memory.project_id, task_id=task_id,
            lookup=self.task_priority, own_priority=task.get('priority'),
        )

    def _passes_dispatch_gates(
        self,
        task: dict,
        tid: str,
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict] | None = None,
        *,
        external_status_cache: dict[str, str] | None = None,
        external_resolver_failed: bool = False,
        delivered_check_cache: dict[str, bool] | None = None,
        terminal_dep_records: dict[str, dict] | None = None,
        deferred_terminal_deps: Collection[str] = frozenset(),
        set_aside: str | None = None,
    ) -> tuple[bool, str | None]:
        """Check whether *task* passes every dispatch gate but the started check.

        Candidacy (:meth:`_eligible_for_dispatch`) and the confirmation of a
        claimed winner (:meth:`_confirm_claim`, whose task is started by its
        own claim) both decide through this one predicate.

        This method is a **pure predicate** — it has no side effects and may be
        called any number of times without surprise.  In particular it does *not*
        remove expired entries from ``self._requeue_until``; that bookkeeping is
        the responsibility of :meth:`_gc_expired_cooldowns`, which is called
        once per tick from :meth:`acquire_next` before any dispatch loop.

        *tasks_by_id* is forwarded to :meth:`_deps_satisfied` to enable the
        intra-train merge-deferred allowance (PRD § 9.3).  When ``None``
        (the default), the allowance is disabled — behaviour is identical to
        today.  Both ``acquire_next`` call sites pass the per-tick snapshot.

        *external_status_cache* and *external_resolver_failed* are forwarded
        to :meth:`_deps_satisfied` for the cross-project external dep gate.
        When both default (``None``/``False``), the external gate is skipped —
        behaviour is byte-identical to the pre-external-dep implementation.

        *delivered_check_cache* is forwarded to :meth:`_deps_satisfied` for
        the delivered-check dep-gate (capability-delivered-checks PRD, task
        delta).  When ``None`` (the default), the gate is skipped —
        byte-identical to the pre-delivered-check implementation.

        *terminal_dep_records* is forwarded to :meth:`_deps_satisfied` as the
        additive fallback source for a TERMINAL dep missing from
        *tasks_by_id* (task 2692, δ/ε follow-up — the active-only
        ``get_tasks`` fetch excludes done/cancelled producers). When ``None``
        (the default), the fallback is inert — byte-identical to before this
        param existed.  *deferred_terminal_deps* travels with it: the TERMINAL
        deps whose record the backfill's fetch budget deferred before caching
        (``dependency_verdict.py::deps_verdict``).

        Park GC evaluates the same three caches through
        ``dependency_verdict.py::deps_verdict`` (task 6518), so it and
        dispatch read one dependency predicate.

        *set_aside* names a waiting predecessor for the early-start selection
        and is forwarded to :meth:`_deps_satisfied`, whose gate then passes
        exactly when that predecessor is the one unfinished dependency.
        ``None`` (every ordinary caller) keeps the ordinary dependency gate.

        Returns ``(True, signal_label)`` when all gates pass.
        Returns ``(False, None)`` when any gate fails.  ``signal_label`` is
        the dispatch-cooldown signal for the task (or None), forwarded so the
        caller can pass it to post-dispatch bookkeeping without a second
        evaluation.

        Task 2408 mechanism 1: also refuses dispatch when the task currently
        carries a LIVE claimant (a fresh ``claimant_run_id``/``heartbeat_at``
        pair — see ``shared.task_claimant.has_live_claimant``). A normal
        freshly-pending task has a null claimant (claimant is stamped only at
        dispatch, see ``TaskWorkflow``), so this is a no-op in the common
        case and only fires as a safety net against dispatching into an
        already-claimed worktree (reconcile/race/multi-host). Gated by
        ``config.claimant_dispatch_gate_enabled``.
        """
        if task.get('status') != 'pending':
            return False, None
        if self.config.claimant_dispatch_gate_enabled and has_live_claimant(
            task,
            self._wall_now(),
            timedelta(seconds=self.config.claimant_liveness_ttl_secs),
        ):
            logger.info(
                'Task %s dispatch refused: live claimant %r (task 2408 mechanism 1)',
                tid,
                task.get('claimant_run_id'),
            )
            return False, None
        if self._deferred_watch_gated(task):
            return False, None
        if self._milestone_time_gated(task, self._wall_now()):
            return False, None
        cooldown_deadline = self._requeue_until.get(tid)
        if cooldown_deadline is not None and self._time_source() < cooldown_deadline:
            return False, None
        if not self._deps_satisfied(
            task, status_map, tasks_by_id,
            external_status_cache=external_status_cache,
            external_resolver_failed=external_resolver_failed,
            delivered_check_cache=delivered_check_cache,
            terminal_dep_records=terminal_dep_records,
            deferred_terminal_deps=deferred_terminal_deps,
            set_aside=set_aside,
        ):
            return False, None
        signal_label = self._dispatch_cooldown_signal(task)
        if self._dispatch_cooldown_active(tid, signal_label):
            remaining_secs = (
                self.config.dispatch_cooldown_secs
                - (self._time_source() - self._last_dispatch_at.get(tid, 0.0))
            )
            metadata = task.get('metadata') or {}
            logger.info(
                'Task %s dispatch suppressed by cooldown: signal=%s=%r, remaining=%.1fs',
                tid,
                signal_label,
                metadata.get(signal_label),
                remaining_secs,
            )
            return False, None
        return True, signal_label

    def _bump_skip_and_maybe_park(
        self,
        task_id: str,
        modules: list[str],
        tier: str = DEFAULT_TIER,
    ) -> None:
        """Increment *task_id*'s skip counter; once it is at or past
        ``skip_threshold``, complete its reservation (:meth:`_complete_parks`)
        over every module it has not parked yet.

        *tier* is the task's effective priority — it selects a per-tier
        threshold and lease multiplier.  When the per-tier threshold is
        >= ``_INF_SKIP_THRESHOLD`` (e.g. ``9999`` for low/polish in the
        default config) parking is effectively disabled and the
        ``task_skipped`` event stream is rate-limited to geometric counts.
        """
        if not task_id:
            return
        count = self._skip_count.get(task_id, 0) + 1
        self._skip_count[task_id] = count
        threshold = self.config.fairness.skip_threshold_for(tier)
        # Rate-limit task_skipped for tiers that will never park: emit only
        # at {1, 10, 100, 1000, 10000, ...} so the event store is not flooded.
        should_emit = (
            threshold < _INF_SKIP_THRESHOLD
            or count in _GEOMETRIC_EMIT_COUNTS
        )
        if self.event_store and should_emit:
            self.event_store.emit(
                EventType.task_skipped,
                task_id=task_id,
                data={
                    'skip_count': count,
                    'modules': modules,
                    'priority': tier,
                    'threshold': threshold,
                },
            )
        if count >= threshold:
            self._complete_parks(task_id, modules, tier, skip_count=count)

    def _settle_fairness_on_dispatch(
        self, task_id: str, modules: list[str], priority: str
    ) -> None:
        """End *task_id*'s fairness episode because it just dispatched (task 5308).

        THE single place a dispatch settles fairness state, called for EVERY
        dispatch — pin, timed-gate and scored loops, top or not: the skip count,
        blocked-install streak, ``pin_blocked`` episode (task 6040) and
        ``park_refused`` episode (task 6328) are dropped, and the task's own parks are
        consumed (``reservation_used``, plus ``reservation_restored`` for each
        shadow the clear exposes).  A running task's park would otherwise
        block the installs of every owner it outranks (INV-3) until release,
        which is where partial installs came from.  ``Scheduler.release`` keeps its
        defensive clear only for parks installed AFTER dispatch, e.g. a
        park rehydrated at startup for a task that is already running.
        """
        self._skip_count.pop(task_id, None)
        self._streak_park_install_blocked.clear(task_id)
        self._pin_blocked.forget(task_id)
        self._park_refusals.end(task_id)
        if not self.lock_table.has_parks(task_id):
            return
        source = self.lock_table.reservation_source(task_id)
        restored_pairs = self.lock_table.clear_parks_for(task_id)
        self._emit_reservation(
            EventType.reservation_used,
            task_id,
            {'modules': modules, 'priority': priority},
            source=source,
        )
        self._emit_reservations_restored(restored_pairs)

    def _emit_reservation(
        self,
        event_type: EventType,
        task_id: str,
        data: dict[str, Any],
        *,
        source: ReservationSource,
    ) -> None:
        """Emit one ``reservation_*`` event, stamped with its ``source`` (task 6040).

        Every reservation event goes through here, so ``data.source`` is
        present on all of them and its absence never has to mean anything.
        """
        if self.event_store:
            self.event_store.emit(
                event_type, task_id=task_id, data=data | {'source': source.value}
            )

    def _emit_reservations_restored(
        self, restored_pairs: list[tuple[str, list[str]]]
    ) -> None:
        """``reservation_restored`` for each owner a park removal re-exposed.

        Called AFTER the removal: the source is that of the restored entries
        themselves, read from the table as it now stands.
        """
        for restored_owner, restored_modules in restored_pairs:
            self._emit_reservation(
                EventType.reservation_restored,
                restored_owner,
                {'restored_owner': restored_owner, 'modules': restored_modules},
                source=self.lock_table.reservation_source(restored_owner, restored_modules),
            )

    def _complete_parks(
        self,
        task_id: str,
        modules: list[str],
        priority: ParkPriority,
        *,
        skip_count: int,
    ) -> None:
        """The park completion rule (task 5308): park whatever is still unparked.

        *priority* is the park's priority: the owner's tier for a fairness
        park, or a :class:`PinOrder` for the head pin's reservation (task
        6040).  It alone decides the install rank, the remainder rule
        (:meth:`ModuleLockTable.unparked_modules`), each event's ``source``
        and how the events name the priority (:func:`priority_payload`).

        The remainder is every key of *modules* that *task_id* does not
        already park, at any stack level, in a way that covers *priority*.
        An empty remainder is a fully parked owner: no attempt, no event.
        Otherwise the remainder is installed and exactly one emission decision
        follows:

        - ``reservation_installed`` only when something was NEWLY parked,
          carrying just that increment (plus ``reservation_shadowed`` per
          outranked owner, one with a larger park key
          (``orchestrator/src/orchestrator/lock_table.py::_ParkKey``), pushed
          beneath it);
        - ``reservation_install_blocked`` whenever fewer modules were parked
          than requested — empty and partial installs are one signal.

        The ATTEMPT runs on every qualifying skip, deliberately unthrottled:
        a module whose foreign park clears must be parked on the very next
        skip, or a lower-tier task takes it in between.  Only the blocked
        EVENT is rate-limited, geometrically on the owner's consecutive
        blocked-attempt streak, which any attempt that leaves nothing
        blocked resets, as does the owner's dispatch
        (:meth:`_settle_fairness_on_dispatch`).
        """
        streak = self._streak_park_install_blocked
        source = ReservationSource.source_of_rank(park_rank(priority))
        remainder = self.lock_table.unparked_modules(task_id, modules, priority)
        if not remainder:
            streak.clear(task_id)
            return
        installed, shadowed_pairs = self.lock_table.install_parks(
            task_id, remainder, priority
        )
        blocked = [m for m in remainder if m not in installed]
        if installed:
            logger.info(
                'Task %s reserved modules %s (skip_count=%d, priority=%s)',
                task_id, installed, skip_count, priority,
            )
            self._emit_reservation(
                EventType.reservation_installed,
                task_id,
                {
                    'modules': installed,
                    'skip_count': skip_count,
                    **priority_payload(priority),
                },
                source=source,
            )
            # Emit reservation_shadowed (non-destructive shadow) for each
            # outranked owner (larger park key: lower priority, or the same
            # rank and a later id) whose park was pushed beneath task_id.
            # reservation_evicted is RETAINED as an enum member for historical
            # event-log back-compat but is no longer emitted on preemption.
            for victim, victim_modules in shadowed_pairs:
                self._emit_reservation(
                    EventType.reservation_shadowed,
                    task_id,
                    {
                        'modules': victim_modules,
                        'preempted_by': task_id,
                        'victim': victim,
                        **priority_payload(priority, tier_key='preempted_by_priority'),
                    },
                    source=source,
                )
        if not blocked:
            streak.clear(task_id)
            return
        attempts = streak.bump(task_id)
        if attempts not in _GEOMETRIC_EMIT_COUNTS:
            return
        logger.info(
            'Task %s could not reserve modules %s: a park that outranks it '
            'holds them (attempt %d, skip_count=%d, priority=%s)',
            task_id, blocked, attempts, skip_count, priority,
        )
        self._emit_reservation(
            EventType.reservation_install_blocked,
            task_id,
            {
                'requested': remainder,
                'installed': installed,
                'blocked': blocked,
                'attempts': attempts,
                'skip_count': skip_count,
                **priority_payload(priority),
            },
            source=source,
        )

    # --- Value/h scoring helpers (P1/P2/P3) -----------------------------

    @staticmethod
    def _build_reverse_index(tasks: list[dict]) -> dict[str, set[str]]:
        """Build ``{dep_id -> {tasks_that_depend_on_dep_id}}`` in one pass.

        Replaces the O(N^2) inline dependents scan the legacy sort key used.
        """
        rev: dict[str, set[str]] = {}
        for t in tasks:
            tid = str(t.get('id', ''))
            if not tid:
                continue
            for d in t.get('dependencies', []):
                dep_id = str(d.get('id', d) if isinstance(d, dict) else d)
                if dep_id:
                    rev.setdefault(dep_id, set()).add(tid)
        return rev

    @staticmethod
    def _compute_effective_priorities(
        tasks_by_id: dict[str, dict],
        reverse_index: dict[str, set[str]],
        status_map: dict[str, str],
        override_boosts: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Priority inheritance (P1) with optional boost overlay.

        ``effective_priority(t) = min-rank(own, boost, effective(d) for d in dependents(t))``
        walking only undone dependents (``status not in {done, cancelled}``).

        ``override_boosts`` maps ``task_id -> boost_tier`` for tasks with an
        active priority-override boost.  When provided, the boost tier competes
        in the same min-rank race as the task's own tier and inherited tiers
        from dependents.  Defaults to None (no boost overlay).

        Tri-state DFS guards against dependency cycles: on a cycle the task
        contributes only its own priority and a WARN is logged.
        """
        _boosts: dict[str, str] = override_boosts or {}
        memo: dict[str, str] = {}
        visiting: set[str] = set()
        walked: set[str] = set()

        def walk(tid: str) -> str:
            if tid in memo:
                return memo[tid]
            if tid in visiting:
                logger.warning(
                    'Priority inheritance: cycle detected at task %s; using own priority only',
                    tid,
                )
                task = tasks_by_id.get(tid, {})
                return coerce_tier(task.get('priority'))
            visiting.add(tid)
            task = tasks_by_id.get(tid, {})
            own = coerce_tier(task.get('priority'))
            best_rank = PRIORITY_RANK[own]
            # Fold in boost overlay before the inheritance race.
            boost_tier = _boosts.get(tid)
            if boost_tier is not None:
                boost_rank = PRIORITY_RANK[coerce_tier(boost_tier)]
                if boost_rank < best_rank:
                    best_rank = boost_rank
            for parent_id in reverse_index.get(tid, ()):
                parent_status = status_map.get(parent_id, '')
                if parent_status in ('done', 'cancelled'):
                    continue
                parent_eff = walk(parent_id)
                parent_rank = PRIORITY_RANK[parent_eff]
                if parent_rank < best_rank:
                    best_rank = parent_rank
            visiting.discard(tid)
            walked.add(tid)
            result = PRIORITY_TIERS[best_rank]
            memo[tid] = result
            return result

        for tid in tasks_by_id:
            if tid not in memo:
                walk(tid)
        return memo

    @staticmethod
    def _compute_transitive_counts(
        tasks_by_id: dict[str, dict],
        reverse_index: dict[str, set[str]],
        status_map: dict[str, str],
    ) -> dict[str, int]:
        """CPM proxy (P3): BFS over the reverse-dependency graph per task,
        counting undone descendants.  Memoized per cycle, O(N+E) overall.
        """
        memo: dict[str, int] = {}

        def bfs(root: str) -> int:
            seen: set[str] = set()
            queue: deque[str] = deque([root])
            count = 0
            while queue:
                current = queue.popleft()
                for child in reverse_index.get(current, ()):
                    if child in seen:
                        continue
                    seen.add(child)
                    if status_map.get(child, '') in ('done', 'cancelled'):
                        # Walk through to find further undone descendants (they
                        # may themselves unlock work).
                        queue.append(child)
                        continue
                    count += 1
                    queue.append(child)
            return count

        for tid in tasks_by_id:
            memo[tid] = bfs(tid)
        return memo

    def _journal_age_resets(self, resets: Mapping[str, AgeAnchor]) -> None:
        """Journal each applied reset (INV-11)."""
        if not self.event_store:
            return
        for tid, a in resets.items():
            self.event_store.emit(
                EventType.age_anchor_reset,
                task_id=tid,
                data={'anchor': a.anchor, 'pending_since': a.pending_since},
            )

    def _compute_score_legacy(
        self,
        tier: str,
        age: int,
        transitive_count: int,
    ) -> float:
        """The pre-C2 dispatch score, still live as the I-6 fallback.

        ``score = TIER_BASE[tier] + min(α*age + β*log1p(trans), TIER_WIDTH - 1)``,
        where *age* is a newer-task count (``age_anchors.py::AgeAnchors.age``), not seconds.
        A tick whose anchor coverage is below
        ``scoring.new_scoring_min_anchor_coverage`` scores every candidate
        with this formula.
        """
        tier = coerce_tier(tier)
        base = TIER_BASE[tier]
        age_bonus = self.config.age_alpha * float(age)
        cpm_bonus = self.config.cpm_beta * math.log1p(max(0, transitive_count))
        bonus = min(age_bonus + cpm_bonus, float(TIER_WIDTH - 1))
        return float(base) + bonus

    def _compute_score(
        self,
        tier: str,
        *,
        age_secs: float,
        transitive_count: int,
        has_work_product: bool,
    ) -> float:
        """The C2 dispatch score: tier base plus three independently budgeted terms.

        No term is clipped against another, and ScoringConfig's validators keep
        the budgets' sum inside one tier (plans/scheduler-dispatch-scoring-and-
        lock-layer-prd.md C2, I-1, I-2).  Keyword-only so a caller can never
        hand a newer-task count where seconds are meant.
        """
        cfg = self.config.scoring
        cpm = cfg.cpm_budget * math.log1p(min(max(0, transitive_count), cfg.cpm_d_cap)) / math.log1p(cfg.cpm_d_cap)
        a = max(0.0, age_secs)
        age = cfg.age_budget * a / (a + cfg.age_half_secs)
        continuity = cfg.continuity_credit if has_work_product else 0.0
        return float(TIER_BASE[coerce_tier(tier)]) + cpm + age + continuity

    def _emit_override_diff_events(
        self,
        prev: dict[str, OverrideRow],
        cur: dict[str, OverrideRow],
    ) -> None:
        """Diff prev vs cur override snapshots and emit override change events.

        Called once per tick after all in-memory override mutations are complete.
        Each change in ``boost_tier`` emits exactly one event per task per tick.
        Pin-state diffs emit ``task_pinned`` / ``task_unpinned`` per task, and a
        SINGLE ``pin_queue_reordered`` event per tick when any ``pin_order`` shifts.

        **Pin-order observation contract** (decided in task 1290)

        These pin/override events are **observability-only** and may lag
        OverrideStore / MCP writes by one tick (they are emitted at the end of
        the first ``acquire_next()`` call that follows an override mutation).

        ``pin_queue_reordered`` is emitted **only** when a pure reorder occurs
        — that is, when one or more tasks that were already pinned shift to a
        different ``pin_order`` via ``reorder_pin_queue()``.  It carries the
        complete post-change ordering in ``data['new_order']`` (a list of
        task-ids, ascending by new pin_order).

        ``pin_queue_reordered`` is intentionally **NOT** emitted on pin add
        (``task_pinned``) or pin remove (``task_unpinned``): the add/remove is
        already fully described by those events, and emitting a reorder event
        on top would be redundant noise with no additional information.

        Consumer strategies for determining current pin order:

        (i)  **Event recomposition** — replay events in emission order:
             ``task_pinned`` → append ``task_id`` to the ordered list;
             ``task_unpinned`` → remove ``task_id`` from the list;
             ``pin_queue_reordered`` → replace the list with ``new_order``.
             This strategy is eventually consistent (lags by at most one tick).

        (ii) **Authoritative snapshot** (preferred for "always-current" needs)
             — call ``OverrideStore.get_pin_queue(project_root)`` or read
             ``snapshot.pin_queue`` from the scheduler's public API directly.
             No event recomposition needed; used by consumers such as MCP
             ``get_pin_queue`` tools and dashboard scheduler pages.

        See also: ``EventType`` pin-events comment block in ``event_store.py``
        for the same contract at the taxonomy definition.
        """
        if not self.event_store:
            return
        all_ids = set(prev) | set(cur)
        pin_queue_changed = False
        for tid in all_ids:
            prev_row = prev.get(tid)
            cur_row = cur.get(tid)

            # --- boost_tier diffs ---
            prev_boost = prev_row.boost_tier if prev_row else None
            cur_boost = cur_row.boost_tier if cur_row else None
            if prev_boost != cur_boost:
                if cur_boost is not None:
                    self.event_store.emit(
                        EventType.priority_override_set,
                        task_id=tid,
                        data={'boost_tier': cur_boost},
                    )
                else:
                    self.event_store.emit(
                        EventType.priority_override_cleared,
                        task_id=tid,
                        data={'previous_boost_tier': prev_boost},
                    )

            # --- pin state diffs ---
            prev_pinned = prev_row.pinned if prev_row else False
            cur_pinned = cur_row.pinned if cur_row else False
            if prev_pinned != cur_pinned:
                # A task was pinned or unpinned.  Emit task_pinned / task_unpinned
                # for the individual task but do NOT set pin_queue_changed.
                # pin_queue_reordered is deliberately withheld on add/remove —
                # see the "Pin-order observation contract" in the method docstring
                # for the full rationale and consumer guidance (task 1290).
                if cur_pinned:
                    self.event_store.emit(
                        EventType.task_pinned,
                        task_id=tid,
                        data={'pin_order': cur_row.pin_order if cur_row else None},
                    )
                else:
                    self.event_store.emit(
                        EventType.task_unpinned,
                        task_id=tid,
                        data={
                            'previous_pin_order': (
                                prev_row.pin_order if prev_row else None
                            )
                        },
                    )
            elif prev_pinned and cur_pinned:
                # Both pinned — detect pin_order shift (signals a pure reorder).
                # Only fires for tasks that were already in the queue and moved
                # to a different position (via reorder_pin_queue).
                prev_order = prev_row.pin_order if prev_row else None
                cur_order = cur_row.pin_order if cur_row else None
                if prev_order != cur_order:
                    pin_queue_changed = True

            # --- reserve_now diffs (False→True only; True→False is handled by
            # --- reserve_now_consumed / reserve_now_refused at the short-circuit)
            prev_rn = prev_row.reserve_now if prev_row else False
            cur_rn = cur_row.reserve_now if cur_row else False
            if not prev_rn and cur_rn:
                self.event_store.emit(
                    EventType.reserve_now_armed,
                    task_id=tid,
                    data={},
                )

        # One ``pin_queue_reordered`` event per tick for any pin_order change.
        # Derive the new order from the in-memory ``cur`` snapshot (no second
        # SQLite round-trip — the post-GC snapshot is already authoritative).
        if pin_queue_changed:
            new_order = [
                tid
                for tid, _ in sorted(
                    ((t, r) for t, r in cur.items() if r.pinned),
                    key=lambda x: (x[1].pin_order if x[1].pin_order is not None else 0),
                )
            ]
            self.event_store.emit(
                EventType.pin_queue_reordered,
                data={'new_order': new_order},
            )

    def _drain_park_eviction_requests(self, ctx: TickContext) -> None:
        """Drain queued park-eviction requests and apply force_clear for dead owners.

        Called once per acquire_next tick immediately ahead of the owner-state
        park-GC sweep so the operator audit event (reservation_force_evicted)
        wins over park-GC's reservation_expired for the same dead owner.

        D4 guard (df-1865 destructive-eviction starvation): if the owner may
        still hold parks (:meth:`_park_hold_refusal` names no refusal), the
        row is consumed (one-shot) but force_clear is NOT applied — a
        reservation_force_evict_refused event is emitted instead.  The lever
        is therefore refused for exactly the owners park GC keeps.

        For each drained task_id (dead owner):
          - force_clear + pop _skip_count
          - emit reservation_force_evicted when modules is non-empty
          - emit reservation_restored for each newly-exposed shadow
        """
        if not self._park_eviction_store:
            return
        for task_id in self._park_eviction_store.drain(self._project_root):
            source = self.lock_table.reservation_source(task_id)
            if self._park_hold_refusal(ctx, task_id) is None:
                self._emit_reservation(
                    EventType.reservation_force_evict_refused,
                    task_id,
                    {'reason': 'live_owner'},
                    source=source,
                )
                continue
            modules, restored = self.lock_table.force_clear(task_id)
            self._skip_count.pop(task_id, None)
            # Ghost-owner silent no-op contract (PRD INV-idempotence):
            # If the owner has zero parks (already reaped by park-GC between
            # enqueue and drain, or never held any), modules is [] and NO
            # reservation_force_evicted event is emitted.  The row is still
            # consumed (one-shot), so the table does not grow unbounded.
            # The silence is intentional: suppressing the event keeps the
            # audit log meaningful — reservation_force_evicted ⇒ something
            # was actually cleared.  Operators who see no event after enqueueing
            # can infer the park was already gone.  See design decision
            # §"Emit reservation_force_evicted only when … modules non-empty".
            if modules:
                self._emit_reservation(
                    EventType.reservation_force_evicted,
                    task_id,
                    {'owner': task_id, 'modules': modules},
                    source=source,
                )
            self._emit_reservations_restored(restored)

    def _note_fm_read_failure(self) -> None:
        """Record one more consecutive fm-read-failure tick (survey C3).

        Bumps ``self._fm_read_failure_streak`` and emits
        ``park_eviction_deferred_fm_unavailable`` (cheap, append-only
        observability — one per deferred drain) so operators can see the
        outage window in the event store.  Once the streak crosses
        ``_FM_READ_FAILURE_ESCALATION_THRESHOLD`` the loud storm-escape L1 is
        filed (deduped — see ``_file_fm_read_storm_escalation``).
        """
        self._fm_read_failure_streak += 1
        if self.event_store:
            self.event_store.emit(
                EventType.park_eviction_deferred_fm_unavailable,
                task_id=None,
                data={'consecutive_failures': self._fm_read_failure_streak},
            )
        if self._fm_read_failure_streak >= _FM_READ_FAILURE_ESCALATION_THRESHOLD:
            self._file_fm_read_storm_escalation(self._fm_read_failure_streak)

    def _reset_fm_read_failure_streak(self) -> None:
        """Zero the fm-read-failure streak after a successful task read."""
        self._fm_read_failure_streak = 0

    def _file_fm_read_storm_escalation(self, streak: int) -> None:
        """File a loud L1 escalation once the fm-read-failure streak persists.

        Deduped by ``has_open_l1`` so a sustained outage (checked every tick
        once past threshold) does not stack duplicate L1s — the operator
        sees exactly one open escalation per outage episode, and a fresh one
        re-files if a human resolves it while fm is still down.

        Best-effort: a missing queue (bare-Scheduler unit tests) is a no-op;
        any submit failure is swallowed so escalation filing never breaks
        the dispatch tick.  Mirrors
        ``Harness._file_scheduler_pause_escalation`` and
        ``Scheduler.trigger_retry_cap_exhausted``'s escalation shape.
        """
        if self.escalation_queue is None:      # bare-Scheduler unit tests stay green
            logger.warning(
                'fm read has failed %d consecutive ticks but no escalation_queue '
                'is wired — skipping storm escalation',
                streak,
            )
            return
        try:
            if self.escalation_queue.has_open_l1(self._FM_READ_STORM_SENTINEL):
                return                          # dedup: one open L1 at a time
            from escalation.models import Escalation
            esc = Escalation(
                id=self.escalation_queue.make_id(self._FM_READ_STORM_SENTINEL),
                task_id=self._FM_READ_STORM_SENTINEL,
                agent_role='orchestrator-scheduler',
                severity='blocking',
                category='infra_issue',
                summary=(
                    f'fused-memory unreadable for {streak} consecutive dispatch '
                    f'ticks — park-eviction drain deferred each tick'
                )[:200],
                detail=(
                    'Scheduler.get_tasks() has failed (exception or parse error) '
                    f'for {streak} consecutive acquire_next ticks. The '
                    'park-eviction drain is deferred on every failed tick to '
                    'protect still-live task owners — draining with empty '
                    'status/task maps would force-evict them, bypassing the D4 '
                    'live-owner guard (survey finding C3 / df-1865).\n\n'
                    'Resolve once fused-memory is confirmed reachable again; '
                    'dispatch resumes automatically on the next successful read.'
                ),
                suggested_action='investigate_fused_memory_connectivity',
                level=1,
            )
            self.escalation_queue.submit(esc)
            logger.warning('Filed L1 fm-read-storm escalation %s', esc.id)
        except Exception:
            logger.warning('Failed to file fm-read-storm escalation', exc_info=True)

    async def _consult_landed_outbox(self, candidate_ids: list[str]) -> set[str]:
        """Consult the injected landed-outbox dispatch gate for each candidate.

        Returns the subset of ``candidate_ids`` the hook gated (task 2156,
        SD-1 / B5): the task's merge already landed on ``main`` and is being
        driven to ``done`` inline by the hook's shared reconcile-to-done
        routine, so it must not be dispatched this tick.  A single set is
        computed here and honored by BOTH the pin loop and the scored loop
        in ``acquire_next`` (mirrors ``_eligible_for_dispatch``'s
        one-source-of-truth property).  Returns the empty set immediately
        without awaiting anything when no hook is installed (default None),
        so bare-Scheduler unit tests are unaffected.

        This is a TOTAL function: it never raises.  The hook performs
        unguarded git I/O (``get_main_sha``/``is_ancestor``) and scheduler
        writes (``get_status``/``mark_done``) via ``reconcile_landed_task``,
        any of which can transiently fail.  Each candidate's consult is
        wrapped individually, so one candidate's failure fails OPEN for that
        candidate alone (treated as not-gated) and can neither abort the
        tick nor stop the remaining candidates from being consulted
        (PROPERTY 1).
        """
        if self._landed_outbox_gate is None:
            return set()
        gated: set[str] = set()
        for tid in candidate_ids:
            try:
                gated_now = await self._landed_outbox_gate(tid)
            except Exception:
                logger.warning(
                    'Landed-outbox dispatch gate raised for task_id=%s — '
                    'failing open (task treated as not-gated, dispatch '
                    'continues) so a git/MCP hiccup can NEVER abort the '
                    'tick (PROPERTY 1)',
                    tid,
                    exc_info=True,
                )
                continue
            if gated_now:
                gated.add(tid)
        return gated

    async def _consult_already_landed(self, candidates: list[dict]) -> set[str]:
        """Consult the injected already-landed dispatch gate for each candidate.

        Returns the subset of ``candidates`` the hook gated (task 2313):
        the task is already fully landed on ``main`` (ancestry / merge-marker
        / content-equivalence) and is being driven to ``done`` inline by the
        hook's own routine, so it must not be dispatched this tick. Returns
        the empty set immediately without awaiting anything when no hook is
        installed (default None), so bare-Scheduler unit tests are
        unaffected — mirrors ``_consult_landed_outbox``.

        This is a TOTAL function: it never raises. The hook performs
        unguarded git I/O (``is_ancestor``/``branch_content_in_main``) and
        scheduler writes (``mark_done``) via ``_mark_in_progress_done``, any
        of which can transiently fail. Each candidate's consult is wrapped
        individually, so one candidate's failure fails OPEN for that
        candidate alone (treated as not-gated) and can neither abort the
        tick nor stop the remaining candidates from being consulted
        (PROPERTY 1).

        The branch view and the pending-escalation snapshot (task 8073) are
        each read once per consult, before the first candidate, and either may
        be ``None``, in which case the gate does that read per candidate. The
        snapshot's staleness bound is stated in
        ``orchestrator/src/orchestrator/already_landed_tick_view.py``.
        """
        if self._already_landed_gate is None:
            return set()
        if not candidates:
            return set()
        tick_view = await _read_consult_snapshot(
            self._callbacks.read_already_landed_tick_view, what='branch view',
        )
        pending_escalations = await _read_consult_snapshot(
            self._callbacks.read_pending_escalations_by_task,
            what='pending escalation snapshot',
        )
        gated: set[str] = set()
        for t in candidates:
            if self.is_deterministic(t):
                # Deterministic tasks bypass the LLM pipeline entirely — no
                # worktree, no task branch, no declared diff — so there is
                # nothing for the ancestry/content check to resolve against.
                continue
            tid = str(t.get('id', ''))
            try:
                gated_now = await self._already_landed_gate(
                    tid,
                    task=t,
                    tick_view=tick_view,
                    pending_escalations=pending_escalations,
                )
            except Exception:
                logger.warning(
                    'Already-landed dispatch gate raised for task_id=%s — '
                    'failing open (task treated as not-gated, dispatch '
                    'continues) so a git/MCP hiccup can NEVER abort the '
                    'tick (PROPERTY 1)',
                    tid,
                    exc_info=True,
                )
                continue
            if gated_now:
                gated.add(tid)
        return gated

    # ---- acquire_next tick phases (W10-β) ----
    #
    # Each `_phase_*` method below is one ordered, side-effecting step of the
    # `acquire_next` tick, in `Scheduler._TICK_PHASE_ORDER` order. Every
    # phase takes the per-tick `TickContext` and returns either `_CONTINUE`
    # (proceed to the next phase) or a `TickOutcome` (end the tick with that
    # assignment). Docstrings declare each phase's ctx reads/writes.

    async def _phase_backfill_dep_status(self, ctx: TickContext) -> object:
        """Backfill dep-status for local deps missing from status_map.

        Reads: ``ctx.tasks``. Writes: ``ctx.status_map`` (updated in place
        on a clean backfill; left as-is — fail-safe-wait — on a degraded
        resolver result). Correctness crux (γ2): the active-only
        ``get_tasks`` filter drops terminal tasks from the result, so
        dep-ids referencing DONE/CANCELLED tasks are absent from
        ``ctx.status_map``, and ``_deps_satisfied`` reads
        ``status_map.get(dep_id, 'unknown')`` — those deps would block
        dispatching forever without this backfill. Consumes
        ``_iter_pending_deps_in`` (task 2124) for all three inner passes
        (degraded-bump, recovered-clear, still-missing-bump) — CONSUMED
        here, not re-collapsed into a hand loop. Always continues.
        """
        read = await self._read_dep_statuses(ctx.tasks, ctx.status_map)
        self._apply_dep_statuses(ctx.tasks, read, ctx.status_map)
        return _CONTINUE

    async def _read_dep_statuses(
        self, tasks: list[dict], status_map: Mapping[str, str],
    ) -> DepStatusRead:
        """The read part of the dep-status backfill: ask for every dep id the fetch left out."""
        all_dep_ids: set[str] = set()
        for t in tasks:
            for d in (t.get('dependencies') or []):
                dep_id = str(d.get('id', d) if isinstance(d, dict) else d)
                if dep_id:
                    all_dep_ids.add(dep_id)
        missing = sorted(all_dep_ids - set(status_map))
        if not missing:
            return DepStatusRead()
        answered, err = await self.get_statuses(ids=missing)
        return DepStatusRead(tuple(missing), answered, err)

    def _apply_dep_statuses(
        self, tasks: list[dict], read: DepStatusRead, status_map: dict[str, str],
    ) -> None:
        """The write part: merge a clean answer into *status_map* and keep the backfill streaks."""
        if not read.requested:
            return
        # The grace threshold reuses max_external_dep_unresolved_cycles: the
        # same "consecutive ticks before loud escalation" semantics as the
        # external-dep resolver-degraded path this mirrors.
        threshold = self.config.max_external_dep_unresolved_cycles
        if read.degraded:
            logger.warning(
                'acquire_next: dep-status backfill degraded '
                '(err=%r, missing_dep_ids=%r) — affected pending tasks '
                'held fail-safe-wait',
                read.error,
                list(read.requested),
            )
            for tid, dep_id in _iter_pending_deps_in(tasks, read.requested):
                cnt = self._streak_local_backfill.bump((tid, dep_id))
                if cnt >= threshold:
                    logger.warning(
                        'acquire_next: local dep backfill unresolved '
                        'for %d consecutive ticks '
                        '(task=%s, dep=%s) — possible scheduler '
                        'degradation',
                        cnt,
                        tid,
                        dep_id,
                    )
            return
        status_map.update(read.resolved)
        # Reset the consecutive-tick counters of deps that resolved, so a dep
        # that degrades, recovers and degrades again is not misreported as
        # one streak (mirrors _apply_external_dep_policy's 'done' branch).
        for tid, dep_id in _iter_pending_deps_in(tasks, read.resolved):
            self._streak_local_backfill.clear((tid, dep_id))
        # Partial answer: still-missing ids stay out of status_map, so
        # _deps_satisfied fails safe and waits, now visibly.
        still_missing = read.still_missing
        if still_missing:
            logger.warning(
                'acquire_next: dep-status backfill returned partial '
                'result (missing %d/%d dep ids: %r) — affected '
                'pending tasks held fail-safe-wait',
                len(still_missing),
                len(read.requested),
                sorted(still_missing),
            )
            for tid, dep_id in _iter_pending_deps_in(tasks, still_missing):
                cnt = self._streak_local_backfill.bump((tid, dep_id))
                if cnt >= threshold:
                    logger.warning(
                        'acquire_next: local dep absent from '
                        'backfill for %d consecutive ticks '
                        '(task=%s, dep=%s) — possible '
                        'scheduler degradation',
                        cnt,
                        tid,
                        dep_id,
                    )

    async def _phase_backfill_terminal_dep_records(self, ctx: TickContext) -> object:
        """Backfill fetched TERMINAL dep records missing from tasks_by_id.

        Reads: ``ctx.tasks``, ``ctx.status_map``, ``ctx.tasks_by_id``,
        ``self._terminal_dep_record_cache``.
        Writes: ``ctx.terminal_dep_records`` (task 2692, δ/ε follow-up),
        ``self._terminal_dep_record_cache``.
        Runs immediately after ``backfill_dep_status`` (so ``status_map`` is
        already populated) and before ``delivered_check_gate`` and the
        dispatch loops — all of which consult
        ``ctx.terminal_dep_records`` as an additive fallback source for the
        delivered-check and scheduled-deploy arms of ``_deps_satisfied`` and
        for ``_compute_delivered_check_cache``.

        Correctness crux (mirrors γ2's ``_phase_backfill_dep_status``, but
        for RECORDS rather than statuses): the active-only ``get_tasks``
        fetch that seeds ``ctx.tasks_by_id`` excludes DONE/CANCELLED
        producers, so a just-completed dep carrying
        ``metadata.delivered_checks`` is genuinely absent from
        ``tasks_by_id`` even though ``status_map`` (backfilled above)
        already knows it's terminal. Without this backfill, both
        delivered-check consumers key off ``tasks_by_id.get(dep_id)`` and
        silently skip the gate entirely (task 2692's root cause).

        Gated by a non-empty missing-id set — zero extra cost when nothing
        is missing. NOT gated by ``config.delivered_checks.enabled``: the
        scheduled-deploy hold reads these records too, and the
        delivered-check arm is switched off by its own ``None`` cache. Only
        PENDING tasks' deps are considered, and only deps whose
        ``status_map`` entry is TERMINAL.

        Cross-tick record cache (task 2692, reviewer_comprehensive
        performance amendment): a dep_id already present in
        ``self._terminal_dep_record_cache`` is served straight into
        ``ctx.terminal_dep_records`` with NO ``get_task`` call at all,
        PROVIDED :func:`_terminal_record_is_immutable` holds: it carries no
        ``metadata.delivered_checks`` and is not a scheduled self-deploy
        still awaiting its restart (whose ``deploy_state.phase`` the
        settler advances later). Without this, every pending task's
        completed local deps would be re-fetched on EVERY tick forever. A
        mutable cached record is instead treated as a cache MISS and
        re-fetched every sweep (task 2977, closing the loop with task
        2975's descriptor-digest
        self-heal): otherwise an operator's in-place correction of a DONE
        dep's check descriptor, at a fixed main SHA, would be served
        stale forever, since this phase is the sole source
        ``ctx.terminal_dep_records`` is populated from. Only dep_ids that
        miss this cache (absent, or present-but-checks-carrying) are
        actually fetched below (and then (re)stashed into it for next
        time). Boundary: adding delivered_checks to a previously-checkless,
        already-warmed record is not observed until an orchestrator
        restart resets the cache.

        Those still-uncached fetches are further bounded by
        ``config.delivered_checks.max_record_fetches_per_tick``. A tick with
        more candidates than the budget fetches a deterministic prefix (see
        "Budget priority") and logs one bounded WARNING counting the
        deferred ids by group. A deferred id is ``needed`` again next tick
        (never negatively cached). Deferring a held record or a never-cached
        dep is fail-safe: the held record is still served, and the
        never-cached dep is named in ``ctx.deferred_terminal_deps`` so its
        dependents wait (UNKNOWN on the scheduled-deploy arm). A deferred
        checks-carrying re-validation is not served and fails open that
        tick, like a failed fetch. Bound:
        never-cached ids get max(1, budget - H) slots per tick, H being
        that tick's held re-validations, so after a restart N of them are
        all fetched within ceil(N / max(1, budget - H)) ticks (H the largest
        over those ticks) while their fetches succeed. A fetched id is
        cached and leaves the queue; one whose fetch fails competes again
        every tick and, sorting early, keeps its slot.

        Budget priority: held scheduled-deploy re-validations first, since
        only a fresh read releases a hold, but while any never-cached id
        waits they take at most budget - 1 slots; the rest stay served from
        cache, holds in place. Held ids recur every tick until the settler
        releases them, so without that cap they would starve never-cached
        ids forever once H >= budget. At budget 1 held re-validations wait
        while any never-cached id waits, even one that never fetches (their
        holds stay). Then never-cached ids, then checks-carrying
        re-validations (task 2977), so re-validation churn never starves a
        brand-new dep; each group is sorted independently. Re-validation is
        self-limiting: only deps of still-PENDING dependents are ``needed``.
        A ``main_sha``-keyed gate would never see an operator correcting a
        DONE dep's check descriptor in place at a fixed SHA (esc-2911).

        Fetches are issued concurrently via ``asyncio.gather`` over
        ``self.get_task`` (the lean per-id fetch primitive), which already
        returns ``None`` on failure/absence. A cached held scheduled-deploy
        record is served into ``ctx.terminal_dep_records`` before its
        re-fetch, so a re-fetch that returns ``None``, raises, or is
        deferred by the budget leaves that held record in place: the hold
        is released only by a fresh read showing a landed phase (fail-safe,
        WARNING ``hold retained``). Only a not-yet-cached terminal dep that
        fails to fetch fails open: it is left out of
        ``ctx.terminal_dep_records`` (and NOT cached, so it's retried next
        tick), and a pending dependent's delivered-check gate or
        scheduled-deploy hold on it is bypassed this tick, since every
        consumer treats "dep record unavailable" as "not checked"
        (:meth:`_deps_satisfied`, :meth:`_compute_delivered_check_cache`).
        That cold-cache window is a conscious trade-off
        (reviewer_comprehensive robustness amendment): fail-safe-WAIT on
        every unfetchable record risks permanently deadlocking a dependent
        whose dep record genuinely can never be fetched. A bounded WARNING
        names every such bypass. An unexpected failure of the collection or
        the fetch is handled by the read part's one fail-safe (see
        :meth:`_read_terminal_dep_records`). Always continues.
        """
        read = await self._read_terminal_dep_records(ctx.tasks, ctx.status_map, ctx.tasks_by_id)
        self._apply_terminal_dep_records(read, ctx)
        return _CONTINUE

    async def _read_terminal_dep_records(
        self,
        tasks: list[dict],
        status_map: Mapping[str, str],
        tasks_by_id: Mapping[str, dict],
    ) -> TerminalRecordRead:
        """The read part of the terminal-record backfill: serve from the cache, fetch the rest.

        Reads ``self._terminal_dep_record_cache`` by key only and never adds
        to it.  It never raises: this is the backfill's one fail-safe, for the
        ordinary pass and the task picture alike.  An unexpected failure logs
        a WARNING and answers with what was planned before it, so a failed
        fetch still serves the cached records (a held record stays held) and
        still names the deferred deps, while each of its fetches reads as
        unreadable.
        """
        read = TerminalRecordRead()
        try:
            read = self._plan_terminal_dep_fetches(tasks, status_map, tasks_by_id)
            if not read.ordered:
                return read
            fetched = await asyncio.gather(*(self.get_task(dep_id) for dep_id in read.ordered))
            return replace(read, fetched=dict(zip(read.ordered, fetched, strict=True)))
        except Exception:
            logger.warning(
                'terminal dep record read failed unexpectedly — serving the cached records only',
                exc_info=True,
            )
            return read

    def _plan_terminal_dep_fetches(
        self,
        tasks: list[dict],
        status_map: Mapping[str, str],
        tasks_by_id: Mapping[str, dict],
    ) -> TerminalRecordRead:
        """Which terminal dep records the cache serves, and which the budget lets this read fetch."""
        needed: set[str] = set()
        for t in tasks:
            if t.get('status') != 'pending':
                continue
            for d in (t.get('dependencies') or []):
                dep_id = str(d.get('id', d) if isinstance(d, dict) else d)
                if not dep_id or dep_id in tasks_by_id:
                    continue
                if status_map.get(dep_id) not in TERMINAL_STATUSES:
                    continue
                needed.add(dep_id)

        served: dict[str, dict] = {}
        held: set[str] = set()
        new: list[str] = []
        revalidate: list[str] = []
        for dep_id in needed:
            cached = self._terminal_dep_record_cache.get(dep_id)
            # A warmed record skips the re-fetch ONLY while immutable; a held
            # record is served AND re-fetched, since only an affirmative
            # fresh read releases its hold (see the phase docstring).
            if cached is None:
                new.append(dep_id)
            elif _terminal_record_is_immutable(cached):
                served[dep_id] = cached
            elif awaits_scheduled_restart(cached.get('metadata')):
                served[dep_id] = cached
                held.add(dep_id)
            else:
                revalidate.append(dep_id)
        if not (held or new or revalidate):
            return TerminalRecordRead(served=served)

        # "Budget priority" in the phase docstring; each group sorted.
        budget = self.config.delivered_checks.max_record_fetches_per_tick
        held_cap = budget - 1 if new else budget
        ordered = (sorted(held)[:held_cap] + sorted(new) + sorted(revalidate))[:budget]
        return TerminalRecordRead(
            served=served,
            held=frozenset(held),
            new=frozenset(new),
            revalidate=frozenset(revalidate),
            ordered=tuple(ordered),
        )

    def _apply_terminal_dep_records(self, read: TerminalRecordRead, ctx: TickContext) -> None:
        """The write part: hand the records to the pass and cache the fresh ones."""
        ctx.terminal_dep_records.update(read.records)
        deferred = read.deferred
        if deferred:
            ctx.deferred_terminal_deps = read.deferred_new
            candidates = read.held | read.new | read.revalidate
            logger.warning(
                'acquire_next: terminal dep record backfill has %d '
                'dep(s) to fetch this tick (%d held, %d new, %d '
                're-validation), exceeding '
                'delivered_checks.max_record_fetches_per_tick (%d) — fetching '
                '%d, deferring %d (%d held, %d new, %d re-validation) '
                'to a later tick.',
                len(candidates), len(read.held), len(read.new),
                len(read.revalidate),
                self.config.delivered_checks.max_record_fetches_per_tick,
                len(read.ordered), len(deferred),
                len(deferred & read.held),
                len(deferred & read.new),
                len(deferred & read.revalidate),
            )
        for dep_id in read.ordered:
            record = read.fetched.get(dep_id)
            if record is not None:
                self._terminal_dep_record_cache[dep_id] = record
            elif dep_id in read.held:
                logger.warning(
                    'acquire_next: terminal dep %s record fetch '
                    'returned None (transient?) — hold retained: the '
                    'cached scheduled-deploy record is served and its '
                    'dependents stay held this tick; will retry next tick.',
                    dep_id,
                )
            else:
                logger.warning(
                    'acquire_next: terminal dep %s record fetch '
                    'returned None (transient?) — any pending '
                    "dependent's delivered-check gate on this dep, or "
                    'scheduled-deploy hold on this not-yet-cached dep, '
                    'is bypassed (fail-open, not affirmatively passed) '
                    'this tick; will retry next tick.',
                    dep_id,
                )

    async def _phase_drain_park_eviction(self, ctx: TickContext) -> object:
        """Hygiene: drain queued operator force-evict requests.

        Reads: the same ctx fields as ``park_gc``, through the park-hold
        predicate. Writes: none on ctx (mutates the park-eviction store +
        lock table directly via ``_drain_park_eviction_requests``). Runs
        immediately ahead of ``park_gc``, so an operator eviction emits
        reservation_force_evicted rather than being pre-empted by
        reservation_expired for the same owner. Always continues.
        """
        self._drain_park_eviction_requests(ctx)
        return _CONTINUE

    async def _phase_park_gc(self, ctx: TickContext) -> object:
        """Hygiene: owner-state park-GC sweep.

        Reads: ``ctx.status_map``, ``ctx.tasks_by_id``, ``ctx.external_cache``,
        ``ctx.external_resolver_failed``, ``ctx.delivered_check_cache``,
        ``ctx.terminal_dep_records``. Writes: none on ctx (mutates
        ``self.lock_table``/``self._skip_count`` and emits
        reservation_expired/reservation_restored events). Replaces the
        wall-clock lease mechanic: every park whose owner fails the
        park-hold predicate (:meth:`_park_hold_refusal`) is expired now, and
        the owner's skip count goes with it. Runs after
        ``external_dep_policy`` and ``delivered_check_gate``, so the
        dependency arm sees this tick's caches, and before ``reserve_now``
        and the dispatch loops, so none builds on a dead park. Always
        continues.
        """
        for owner in self._expire_parks(partial(self._park_hold_refusal, ctx)):
            self._skip_count.pop(owner, None)
        return _CONTINUE

    def _park_hold_refusal(self, ctx: TickContext, owner: str) -> str | None:
        """The park-hold predicate: why *owner* may not hold parks, or None if it may.

        An owner may hold parks, pin reservations included, iff it is pending
        and its dependencies are not known to be unsatisfied (esc-6040-7
        D1/D2).  The status test is an allowlist, so any status other than
        pending fails closed.  This is THE home of the owner-state
        ``reservation_expired`` reason vocabulary, first match wins:

        - ``'terminal:<status>'`` — done or cancelled;
        - ``'missing'`` — absent from this tick's task read;
        - ``'not_pending:<status>'`` — any other non-pending status;
        - ``'deps_unsatisfied'`` — a local dependency is unsatisfied;
        - ``'deps_unsatisfied:external'`` — the resolver reports a
          cross-project dependency other than done;
        - ``'deps_unsatisfied:delivered_check'`` — a dependency's delivered
          check ran and failed;
        - ``'deps_unsatisfied:scheduled_deploy'`` — a dependency is a
          scheduled self-deploy whose restart is not yet verified.

        A dependency that is merely UNKNOWN this tick keeps the parks:
        expiry needs affirmative evidence
        (``dependency_verdict.py::deps_verdict``).  Park GC expires on this
        predicate; the operator eviction drain and ``reserve_now`` consult
        the same one.
        """
        status = ctx.status_map.get(owner)
        if status in TERMINAL_STATUSES:
            return f'terminal:{status}'
        if owner not in ctx.tasks_by_id:
            return 'missing'
        if status != TaskStatus.PENDING:
            return f'not_pending:{status}'
        verdict = deps_verdict(
            ctx.tasks_by_id[owner], ctx.status_map, ctx.tasks_by_id,
            external_status_cache=ctx.external_cache,
            external_resolver_failed=ctx.external_resolver_failed,
            delivered_check_cache=ctx.delivered_check_cache,
            terminal_dep_records=ctx.terminal_dep_records,
            deferred_terminal_deps=ctx.deferred_terminal_deps,
        )
        if verdict.state is not DepState.UNSATISFIED:
            return None
        if verdict.kind is DepKind.LOCAL:
            return 'deps_unsatisfied'
        return f'deps_unsatisfied:{verdict.kind}'

    def _expire_parks(
        self,
        reason_of: Callable[[str], str | None],
        *,
        source: ReservationSource | None = None,
    ) -> list[str]:
        """Remove the parks of every owner *reason_of* names a reason for; return them.

        THE one place ``reservation_expired`` is built.  Without *source*,
        every entry of each named owner goes, and the event carries the
        owner's own source as it stood before the removal.  With *source*,
        only the owner's entries of that source go (task 6040: a released pin
        reservation leaves its owner's fairness parks in place), and the
        event names that source.  Reasons and sources are captured while
        ``prune_owners`` evaluates the predicate, i.e. before any owner is
        removed; then ``reservation_expired`` is emitted per evicted owner,
        followed by ``reservation_restored`` for every shadow the removals
        exposed.
        """
        expiring: dict[str, tuple[str, ReservationSource]] = {}

        def _expires(owner: str) -> bool:
            reason = reason_of(owner)
            if reason is None:
                return False
            expiring[owner] = (reason, source or self.lock_table.reservation_source(owner))
            return True

        evicted, restored = self.lock_table.prune_owners(_expires, source=source)
        for owner in evicted:
            reason, owner_source = expiring[owner]
            self._emit_reservation(
                EventType.reservation_expired, owner, {'reason': reason}, source=owner_source
            )
        self._emit_reservations_restored(restored)
        return evicted

    async def _phase_stale_sweep(self, ctx: TickContext) -> object:
        """Hygiene: sweep stale per-task bookkeeping + streak counters.

        Reads: ``ctx.status_map``, ``ctx.tasks_by_id``. Writes:
        ``ctx.stale_ids``. Drops ``_last_dispatch_at`` / ``_skip_count`` /
        ``_module_cache`` entries and the age anchors for tasks that are
        (a) in a terminal status, or (b) absent from tasks_by_id
        (active-only filter dropped them), recording each dropped id in
        ``ctx.stale_ids``; ``AgeAnchors.record_departures`` records each
        anchor so a return restores it. Then sweeps every
        registered ``StreakRegistry`` counter (task 2124) via
        ``self._streak_registry.gc`` — CONSUMED here, not re-collapsed
        into a hand loop — unioning in tasks that left the candidate pool
        for a non-terminal, non-eligible status (starvation-only sweep
        set). The FOUR *escalating* streaks — the two delivered-check
        streaks (``delivered_fail`` / ``delivered_hold``, task 2743) plus
        the two external-dep streaks (``external_unresolved`` /
        ``resolver_degraded``, task 2746) — are NARROWED via ``overrides``
        to sweep ONLY on genuinely-terminal dependents (``terminal_ids``),
        NOT on transient active-fetch absence — so a still-pending
        gate-held dependent's grace streak survives a one-tick
        disappearance around a main advance and can still reach its
        clear-then-fire threshold and emit the born-at-L2 escalation. The
        two NON-escalating external-dep streaks — ``hold`` (visibility-only
        ``external_dep_gate_held`` events) and ``local_backfill``
        (``logger.warning`` only) — are deliberately LEFT on the broad
        terminal-or-absent ``stale_ids`` sweep: neither has a born-at-L2
        escalation that a transient-absence reset could permanently
        suppress, so narrowing them would only keep their counters alive
        unnecessarily. It also drops the first-eligible stamp of a task that a
        live status read shows done or cancelled, and never on absence alone
        (plans/priority-at-later-gates-prd.md §6.2). Always continues.
        """
        stale_ids: set[str] = set()
        terminal_ids: set[str] = set()
        all_tracked: set[str] = (
            set(self._last_dispatch_at)
            | set(self._skip_count)
            | set(self._module_cache)
            | self.age_anchors.tracked_ids()
        )
        for tid_str in all_tracked:
            is_terminal = ctx.status_map.get(tid_str) in TERMINAL_STATUSES
            if is_terminal:
                terminal_ids.add(tid_str)
            if is_terminal or tid_str not in ctx.tasks_by_id:
                self._last_dispatch_at.pop(tid_str, None)
                self._skip_count.pop(tid_str, None)
                self._module_cache.pop(tid_str, None)
                stale_ids.add(tid_str)
        self.age_anchors.record_departures(stale_ids)
        self._forget_starvation_inputs(ctx.status_map)
        await self._drop_finished_first_eligible(ctx)
        starvation_non_eligible = {
            tid for tid in self._starvation_escalated
            if ctx.status_map.get(tid) in _STARVATION_NON_ELIGIBLE
        }
        # The FOUR escalating streaks — delivered_fail/delivered_hold
        # (task 2743) and external_unresolved/resolver_degraded (task 2746)
        # — are GC'd ONLY on genuinely-terminal dependents (terminal_ids ⊆
        # stale_ids), never on transient active-fetch absence — so a
        # still-pending gate-held dependent's grace streak survives a
        # one-tick disappearance around a main advance and can still reach
        # its clear-then-fire threshold. The two NON-escalating external-dep
        # streaks — hold (visibility-only external_dep_gate_held events) and
        # local_backfill (logger.warning only) — are deliberately LEFT on
        # the base terminal-or-absent stale_ids sweep: neither escalates, so
        # a transient-absence reset suppresses nothing worth protecting, and
        # narrowing them would only keep their counters alive unnecessarily.
        #
        # Accepted trade-off (tasks 2743/2746): because the four narrowed
        # streaks no longer sweep on the absent-from-tasks_by_id path, a
        # non-terminal dependent that is *permanently* removed from the DB
        # (deleted while gate-held, never reaching a terminal status in
        # status_map) leaves its delivered_fail/delivered_hold/
        # external_unresolved/resolver_degraded int behind here. That entry
        # is bounded — once the dependent is gone the gate phase stops
        # bumping it, so it can't grow — and this sqlite-rowid scheme doesn't
        # reuse task ids, so a stale key is never re-associated with a new
        # task. We deliberately keep the leak (a negligible, frozen int per
        # genuinely-vanished dependent) rather than reinstate the absent-path
        # sweep, which would re-open the transient-absence reset this fix
        # exists to close. The direction is fail-safe: it can only preserve a
        # streak, never suppress a pending dependent's threshold escalation.
        await self._streak_registry.gc(
            stale_ids,
            extra={'starvation': starvation_non_eligible},
            overrides={
                'delivered_fail': terminal_ids,
                'delivered_hold': terminal_ids,
                'external_unresolved': terminal_ids,
                'resolver_degraded': terminal_ids,
            },
        )
        ctx.stale_ids = stale_ids
        return _CONTINUE

    async def _phase_cooldown_gc(self, ctx: TickContext) -> object:
        """Hygiene: GC the requeue-cooldown dict.

        Reads/writes: none on ctx (mutates ``self._requeue_until``
        directly via ``_gc_expired_cooldowns``). Runs before both the
        scored-candidate loop and the pin-dispatch loop so both observe
        post-GC state, matching the contract previously provided by the
        lazy per-call delete inside ``_eligible_for_dispatch``. Always
        continues.
        """
        self._gc_expired_cooldowns()
        return _CONTINUE

    def _emit_recovery_disposition(
        self,
        task_id: str | None,
        *,
        reason: LeaveReason,
        shape: str,
        rows: Sequence[Any] | None,
    ) -> None:
        """DESCRIBE one already-reached blocked-redispatch skip — never change it.

        Thin config-reading adapter over ``orchestrator.recovery_emission``
        (the Harness has the same-shaped ``_emit_recovery_disposition``): the
        module stays pure and injectable, this supplies ``self.event_store``,
        the tracker and the config.  The caller has ALREADY decided; this only
        writes down what it decided and why.  The canonical WHY for the whole
        mechanism is ``recovery_emission``'s module docstring — not restated
        here, and not restated at the call sites.

        ``rows`` is the task's open escalations, or ``None`` when the store
        could not be READ (``classify_pins``' store-unavailable third state,
        never collapsed into "no records").

        ``task_id=None`` is a PROCESS-scoped notice with no single subject —
        the queue-absent case.  With no subject there is no per-subject
        signature to track, so it is gated by a one-shot latch instead of the
        streak tracker; the caller re-arms that latch when the queue reappears.

        This site deliberately does NOT charge the veto-streak escalation.  It
        runs per dispatch TICK, so charging it would file a blocking L1 within
        seconds of a strand appearing rather than after three ~900s sweeps;
        only the sweep-frequency sites charge it (see the adapter's twin in
        ``harness.py``).  The tracker is still consulted here — for emission
        CADENCE alone, which is what keeps a per-tick site from storming the
        event store (INV-4).

        Wholly wrapped in try/except: telemetry must never disturb the sweep.
        """
        try:
            cfg = getattr(self.config, 'recovery_emission', None)
            if cfg is None or not cfg.enabled:
                return

            store_unavailable = rows is None
            # Lazily created and getattr-tolerant, for the same reason
            # ``escalation_queue is None`` is tolerated throughout this phase:
            # bare-Scheduler unit tests build minimal instances.
            tracker = getattr(self, '_recovery_veto_tracker', None)
            if tracker is None:
                tracker = RecoveryVetoStreakTracker()
                self._recovery_veto_tracker = tracker

            # Shared with the Harness's twin adapter rather than hand-rolled
            # here: classify_pins is consulted ONLY to bucket the ids for the
            # payload, never for the veto answer.  Since task 3541 the caller
            # has already decided, via `records_pin_blocked_recovery` — the
            # same classification, read for the other question.
            pins = pin_buckets(task_id, rows, store_unavailable=store_unavailable)
            buckets = pins.buckets

            if task_id is None:
                if getattr(self, '_recovery_queue_absent_emitted', False):
                    return
                self._recovery_queue_absent_emitted = True
                streak = 1
            else:
                # ONE definition of this format, shared with the Harness's
                # twin adapter: it decides "unchanged hold, stay quiet" versus
                # "new fact, emit", so two sites spelling it differently would
                # diverge on cadence with nothing failing.
                signature = veto_signature(reason, shape, buckets)
                observation = tracker.observe(
                    RecoverySite.scheduler_blocked_redispatch, task_id, signature,
                )
                if not should_emit_event(
                    observation, threshold=cfg.veto_streak_threshold,
                ):
                    # A quiet repeat of a hold already on record.  Still
                    # OBSERVED (the streak above kept climbing) — just not
                    # re-stated, because this phase runs every dispatch tick.
                    return
                streak = observation.streak

            now = datetime.now(UTC)
            emit_recovery_event(
                event_store=self.event_store,
                # A record actively held the redispatch back -> vetoed.  An
                # unreadable store held nothing: the phase simply could not
                # find out, so it fell through to its fail-safe skip.
                event_type=(
                    EventType.recovery_vetoed
                    if reason is LeaveReason.escalation_pinned
                    else EventType.recovery_left
                ),
                task_id=task_id,
                payload=build_recovery_payload(
                    task_id=task_id,
                    site=RecoverySite.scheduler_blocked_redispatch,
                    shape=shape,
                    reason=reason,
                    escalation_ids=buckets,
                    ages_secs=escalation_ages_secs(
                        as_ageable_records(rows), now=now,
                    ),
                    store_unavailable=store_unavailable or pins.store_unavailable,
                    streak=streak,
                    now=now,
                ),
            )
        except Exception as exc:  # telemetry never disturbs a sweep
            logger.warning(
                'Task %s: recovery-disposition emission failed (non-fatal): %s',
                task_id, exc,
            )

    def _release_recovery_veto_streaks(self, observed: set[str]) -> None:
        """End-of-tick: pop every streak this phase did NOT re-observe.

        ``_emit_recovery_disposition`` seeds a ``(site, task_id)`` tracker
        entry for every task it describes, and this phase runs per dispatch
        TICK — so without a release edge a task vetoed once here and then gone
        done or cancelled would leave its entry behind for the life of the
        process, which is precisely the unbounded growth
        ``RecoveryVetoStreakTracker.clear``'s docstring says the pop exists to
        prevent.

        Driven off the tick's own observed set rather than a per-task "the
        hold ended" signal, for the same reason the Harness's same-named method
        is driven off its sweep tally: a task can stop being held by leaving
        the candidate set entirely, and an edge that only fired for a task this
        phase still visits would never see that.

        Footprint-only, unlike the Harness's version: this site is deliberately
        absent from ``STREAK_CHARGING_SITES``, so there is no alarm to resolve
        — and resolving one here would stand down a record only the
        sweep-frequency sites are entitled to file.

        Whole-body guarded: bookkeeping never aborts a tick phase.
        """
        try:
            tracker = getattr(self, '_recovery_veto_tracker', None)
            if tracker is None:
                return
            site = str(RecoverySite.scheduler_blocked_redispatch)
            for tracked_site, tid in tuple(tracker.tracked()):
                if str(tracked_site) == site and tid not in observed:
                    tracker.clear(tracked_site, tid)
        except Exception as exc:  # bookkeeping never aborts a tick
            logger.warning(
                'recovery veto-streak release failed (non-fatal): %s', exc,
            )

    async def _phase_redispatch_stranded_blocked(self, ctx: TickContext) -> object:
        """Mechanism 2 (task 2408): sweep-redispatch genuinely-stranded
        BLOCKED tasks back to ``pending``.

        Complements mechanism 1 (the live-claimant dispatch refusal in
        :meth:`_eligible_for_dispatch`): together, the scheduler never steps
        into a live claim and always reclaims a dead one, both keyed off
        the same ``claimant_liveness_ttl_secs`` signal.

        A crash-strand and a deliberate park (a human ``/unblock`` session,
        or a deterministic born-at-L2 gate) present IDENTICALLY at the
        claimant layer — both null/stale — so this sweep applies additional
        park-protection guards beyond ``is_stranded_blocked`` before
        flipping (see ``shared.task_claimant.is_stranded_blocked``'s
        docstring). The full gate set is: not actively dispatched, not a
        deterministic task (DESIGN GAP carve-out — a deterministic blocked
        task is either a born-at-L2 gate awaiting human ``resolve_issue``
        or a deploy strand; both are owned exclusively by the deterministic
        gate flow / deterministic-recon sweep, and this generic sweep would
        race or duplicate that flow), not within its post-cancel grace
        window (``workflow_cancel_recent`` — a workflow just
        cancelled/parked it and its finally-block teardown may still be
        writing state, mirrors harness Fix #1b gate 4), not within its
        dispatch/requeue cooldown window, genuinely stranded
        (claimant-liveness), deps resolved, and no open escalation that PINS
        (mirrors Fix #1b gate 5 — protects a non-deterministic human
        ``/unblock`` park, whose null claimant is otherwise indistinguishable
        from a crash-strand).

        "Pins" is ``recovery_pins.records_pin_blocked_recovery``, shared
        verbatim with the harness blocked arm (task 3541, INV-5).  It
        discriminates three pin classes and one category relaxation: a
        QUEUE_HANDOFF (L1/L2, or an L0 whose filer is still live) pins; a
        DEAD_L0 does not, because its handoff has no consumer left; an
        ``info`` record never pins at any level; and a record set consisting
        ENTIRELY of merge-remediable categories does not pin, unless one of
        them needs a human (``escalation.pins.needs_human``), because those
        records ASK for the remediation this sweep performs.  The precedence
        chain itself is documented once, in ``escalation/pins.py``.

        Fails safe (never flips) when the sweep is disabled via
        ``config.stranded_blocked_redispatch_enabled``, when
        ``self.escalation_queue`` is ``None``, or when the queue read RAISES
        — without a readable queue this method cannot verify "no open
        escalation" (the park-protection guard for a non-deterministic human
        ``/unblock`` park), so it must never flip.

        Each of those three skips is now DESCRIBED rather than silent (task
        3535): the escalation veto emits ``recovery_vetoed`` naming the
        pinning ids and their ages, and the two unreadable-store arms emit
        ``recovery_left``.  Emission changes no disposition — see
        :meth:`_emit_recovery_disposition` and, for the whole mechanism,
        ``orchestrator.recovery_emission``'s module docstring.

        **"deps resolved" is LOCAL deps only.** The ``_deps_satisfied`` call
        below intentionally omits ``external_status_cache`` (leaving the
        cross-project external-dep gate inactive, matching legacy
        no-cache-supplied behaviour) instead of forwarding
        ``ctx.external_cache``: this phase runs BEFORE
        ``_phase_external_dep_policy`` in ``_TICK_PHASE_ORDER`` — the phase
        that actually populates ``ctx.external_cache`` from a live
        ``get_external_statuses`` call each tick — so ``ctx.external_cache``
        is always still its empty per-tick default here. Forwarding it would
        make every ``metadata.external_deps`` entry look permanently
        unsatisfied, so a stranded blocked task with external deps would
        never be swept, even long after those deps finish. Omitting it is
        safe: flipping to ``pending`` does not dispatch, so the REAL
        external-dep status is re-checked by ``_phase_external_dep_policy``
        + ``_eligible_for_dispatch`` before the task is ever actually
        assigned.

        Reads: ``ctx.tasks``, ``ctx.status_map``, ``ctx.tasks_by_id``.
        Writes: none on ctx — a task flipped this tick is picked up on the
        NEXT tick (the server row flips via ``set_task_status``, but this
        tick's in-memory ``ctx.tasks`` still reads 'blocked'), avoiding a
        current-tick candidate-set race. The flip goes through
        :meth:`clear_claim_then_set_status`, so a redispatched task never
        carries a claimant that no longer owns it. Always continues.
        """
        if not self.config.stranded_blocked_redispatch_enabled:
            return _CONTINUE
        if self.escalation_queue is None:
            # Task 3535: this fail-safe used to be a completely bare `return`,
            # so a fleet whose queue injection never happened swept nothing,
            # forever, and said nothing about it.  PROCESS-scoped (task_id
            # None) — the whole phase is degraded, not one task — and emitted
            # once rather than once per tick.
            self._emit_recovery_disposition(
                None,
                reason=LeaveReason.escalation_store_unavailable,
                shape=render_shape(None, None, None, None, None),
                rows=None,
            )
            return _CONTINUE
        # The queue is present: re-arm the one-shot notice above.  The Harness
        # attribute-injects the queue AFTER constructing the Scheduler, so
        # "absent" is a state this process genuinely leaves — a latch that
        # never re-armed would silently swallow a LATER outage.
        self._recovery_queue_absent_emitted = False

        now = self._wall_now()
        ttl = timedelta(seconds=self.config.claimant_liveness_ttl_secs)
        # Every task this tick DESCRIBED a skip for.  Read as the complement
        # at the end of the loop: a tracked task absent from it has stopped
        # being held here (or left the candidate set entirely), so its streak
        # entry is popped rather than left to accumulate on a per-tick path.
        described: set[str] = set()

        for task in ctx.tasks:
            if task.get('status') != 'blocked':
                continue
            tid = str(task.get('id', ''))
            try:
                if tid in self._dispatched:
                    continue
                # DESIGN GAP carve-out (mirrors harness Fix #1b / task-1622):
                # a deterministic blocked task is owned exclusively by the
                # deterministic gate flow (born-at-L2 resolve_issue) or the
                # deterministic-recon sweep (deploy strands) — redispatching it
                # here would race/duplicate that flow.  Unconditional: this
                # cheap metadata check runs before any of the pricier checks
                # below, including the escalation-queue I/O.
                if (task.get('metadata') or {}).get('task_kind') == 'deterministic':
                    continue
                # A workflow just cancelled/parked this task; its finally-block
                # teardown may still be writing state (mirrors Fix #1b gate 4).
                if self.workflow_cancel_recent(tid):
                    continue
                # Same dispatch/requeue cooldown deadline check
                # _eligible_for_dispatch uses (monotonic clock).
                cooldown_deadline = self._requeue_until.get(tid)
                if cooldown_deadline is not None and self._time_source() < cooldown_deadline:
                    continue
                if not is_stranded_blocked(task, now, ttl):
                    continue
                if not self._deps_satisfied(task, ctx.status_map, ctx.tasks_by_id):
                    continue
                # Task 3535: the READ is guarded on its own, narrowed out of
                # the broad per-task handler below, so an unreadable store is
                # DESCRIBED as the third state (`recovery_left`) instead of
                # being absorbed as an anonymous skip.  The disposition is
                # byte-identical to what that handler already produced — an
                # unreadable store still skips and never flips, because a
                # false "no open escalation" would redispatch a deliberately
                # parked task (the esc-3163 lesson).
                try:
                    rows = self.escalation_queue.get_by_task(tid, status='pending')
                except Exception:
                    logger.warning(
                        'Task %s: stranded-blocked-redispatch could not READ the '
                        'escalation store; skipping (never flipping) on an '
                        'unreadable store',
                        tid,
                        exc_info=True,
                    )
                    described.add(tid)
                    self._emit_recovery_disposition(
                        tid,
                        reason=LeaveReason.escalation_store_unavailable,
                        shape=render_shape('blocked', False, None, None, None),
                        rows=None,
                    )
                    continue
                # THE VETO — the SHARED predicate (task 3541, INV-5), not a
                # local `bool(rows)`.  This sweep and
                # `Harness._reconcile_one_stranded`'s blocked arm decide the
                # same question ("do this blocked task's open records pin it
                # against its sweep-side remediation?") and used to answer it
                # differently: the harness relaxed on merge-remediable
                # categories (PRD leaf δ) while this site could not, because
                # the relaxation was a private `Harness` staticmethod no
                # scheduler import could reach.  Both now call
                # `recovery_pins.records_pin_blocked_recovery`, so the
                # relaxation matches BY CONSTRUCTION rather than by two
                # maintainers keeping two copies in step.  The two mechanisms
                # still TAKE different actions — the harness re-files or marks
                # done, this sweep re-pends; only the predicate is unified.
                #
                # Consequences at this site, all deliberate: a lone
                # `stranded_blocked` record — the reaper's OWN "please re-pend
                # this task" request, which is exactly what this sweep
                # performs — no longer vetoes its own remediation; an
                # info-severity ANNOTATION no longer vetoes (PRD boundary #8);
                # and a blocking L0 no longer vetoes because its filer is
                # provably dead.  Every escape hatch against a redispatch loop
                # is untouched above: the kill switch, the `_dispatched`
                # membership gate, `workflow_cancel_recent`, the requeue
                # cooldown and `_deps_satisfied`.  The reblock guard is not
                # one: `Harness._check_reblock_guard` counts only
                # escalation-resolution flips, never this one, so it is the
                # predicate's needs-a-human exemption that keeps a merge-entry
                # gate from re-pending here (task 6145).
                #
                # `live_claimant=False` is EXACT, not an assumption:
                # `is_stranded_blocked(task, ...)` returned True immediately
                # above, so no incarnation holds this task and `classify_pins`
                # link 4 reaches its identity-independent branch.
                #
                # `rows` is never `None` here — the `except` arm above already
                # emitted and `continue`d — so the predicate's
                # always-pin-on-unreadable-store branch is a contract this site
                # RELIES on but never reaches.
                if records_pin_blocked_recovery(tid, rows, live_claimant=False):
                    described.add(tid)
                    self._emit_recovery_disposition(
                        tid,
                        reason=LeaveReason.escalation_pinned,
                        # live_claimant=False is free and exact: is_stranded_
                        # blocked just returned True.  The branch state is not
                        # resolved at this site by design, so it renders
                        # 'unknown' rather than being guessed.
                        shape=render_shape('blocked', False, None, True, None),
                        rows=rows,
                    )
                    continue
                logger.warning(
                    'Task %s: crash-stranded-blocked-redispatch — flipping blocked -> '
                    'pending (no live claimant, deps satisfied, %s)',
                    tid,
                    _describe_records_flipped_past(rows),
                )
                await self.clear_claim_then_set_status(tid, 'pending')
            except Exception:
                # Isolation guard (task 2849): a single task's predicate/write
                # failure must never abort the batch — that previously
                # propagated out of this sweep (and the tick-phase loop),
                # silently skipping every genuinely-stranded sibling sorted
                # after this one in ctx.tasks. Log loudly (per the
                # loud-over-silent-degradation / no-silent-fail-soft design
                # invariants) and move on; the sweep is stateless per tick,
                # so this task is simply re-evaluated next tick.
                logger.warning(
                    'Task %s: stranded-blocked-redispatch sweep raised while '
                    'processing this task; isolating so siblings are not '
                    'collateral-stranded',
                    tid,
                    exc_info=True,
                )
                # DESCRIBED, so the release below leaves this task's streak
                # alone: the isolation guard means the phase never reached its
                # verdict, and popping on an unknown verdict would read as
                # "the hold ended" — the opposite of what an exception says.
                described.add(tid)
                continue

        # Complement of `described`: every tracked task this tick did not
        # describe has stopped being held here (task 3535 amendment — see
        # _release_recovery_veto_streaks).  After the loop, so a task the loop
        # skipped for ANY reason (dispatched, cooling down, no longer stranded)
        # releases too, not just one that reached the veto arms.
        self._release_recovery_veto_streaks(described)

        return _CONTINUE

    async def _phase_external_dep_policy(self, ctx: TickContext) -> object:
        """Cross-project external-dep gate (invariant 5 — one batched call
        per tick).

        Reads: ``ctx.tasks``. Writes: ``ctx.external_cache``,
        ``ctx.external_resolver_failed``. Collects the union of
        ``metadata.external_deps`` across all pending tasks; if non-empty
        issues ONE ``get_external_statuses`` call (zero deps → zero
        calls). The per-tick cache is forwarded to ``_eligible_for_dispatch``
        at both call sites below (``_phase_build_candidates`` /
        ``_phase_select_pins``) and read by park GC and the park-eviction
        drain through ``_park_hold_refusal``; ``_apply_external_dep_policy`` runs the
        side-effecting pass (counter increments, escalation callbacks)
        exactly once per tick, wrapped in try/except so a policy-pass
        failure degrades to fail-safe-wait instead of aborting the tick.
        Always continues.
        """
        read = await self._read_external_statuses(ctx.tasks)
        external_cache = dict(read.statuses)
        try:
            await self._apply_external_dep_policy(
                list(read.pending_with_external), external_cache, read.error
            )
        except Exception:
            # A failure in the policy pass (e.g. set_task_status raising inside
            # the _on_external_dep_block callback) must not abort the whole tick.
            # Degrade to a fail-safe wait: the gate stays closed via
            # ctx.external_resolver_failed below, and the policy retries next tick.
            logger.warning(
                'External dep policy pass raised — degrading to fail-safe wait this tick',
                exc_info=True,
            )
        ctx.external_cache = external_cache
        ctx.external_resolver_failed = read.error is not None
        return _CONTINUE

    async def _read_external_statuses(self, tasks: list[dict]) -> ExternalStatusRead:
        """The read part of the external-dep gate: one batched status call, or none."""
        pending_ext_deps: list[tuple[dict, list[str]]] = [
            (t, deps)
            for t in tasks
            if t.get('status') == 'pending'
            and (deps := task_external_deps(t))
        ]
        if not pending_ext_deps:
            return ExternalStatusRead()
        dep_union: list[str] = list({dep for _, deps in pending_ext_deps for dep in deps})
        statuses, err = await self.get_external_statuses(dep_union)
        return ExternalStatusRead(tuple(t for t, _ in pending_ext_deps), statuses, err)

    async def _phase_delivered_check_gate(self, ctx: TickContext) -> object:
        """Delivered-check dep-gate per-tick sweep (capability-delivered-
        checks PRD, task delta).

        Reads: ``ctx.tasks``, ``ctx.status_map``, ``ctx.tasks_by_id``.
        Writes: ``ctx.delivered_check_cache``. Runs immediately after
        ``external_dep_policy`` and before either candidate-dispatch loop
        (``build_candidates`` / ``select_pins``), both of which forward the
        cache into ``_eligible_for_dispatch`` → ``_deps_satisfied``; park GC
        and the park-eviction drain read it through ``_park_hold_refusal``.
        The gate's rules (the kill switch, the pending-task sweep and the
        fail-safe empty cache) live in :meth:`_delivered_check_projection`,
        which this phase drives with the writing sweep
        ``_compute_delivered_check_cache``. Always continues.
        """
        ctx.delivered_check_cache = await self._delivered_check_projection(
            ctx.tasks, ctx.status_map, ctx.tasks_by_id, ctx.terminal_dep_records,
            sweep=self._compute_delivered_check_cache,
        )
        return _CONTINUE

    async def _delivered_check_projection(
        self,
        tasks: list[dict],
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict],
        terminal_dep_records: dict[str, dict],
        *,
        sweep: Callable[
            [list[dict], dict[str, str], dict[str, dict], dict[str, dict]],
            Awaitable[Mapping[str, bool]],
        ],
    ) -> dict[str, bool] | None:
        """The delivered-check gate's projection over *tasks*, by *sweep*.

        The one home of the gate's rules, for the ordinary pass (whose sweep
        writes) and the task picture (whose sweep only reads). *sweep* is
        handed every pending task; it collects the relevant (terminal,
        checked) deps itself, so a dep-free or check-free task is a no-op.

        A sweep that raises (e.g. a transient git error) degrades to a
        fail-safe EMPTY cache: no task gated by an unverified delivered check
        dispatches, and the sweep retries next tick.

        **Kill switch (task 2583, epsilon):** when ``delivered_checks.enabled``
        is ``False`` the answer is ``None`` and *sweep* never runs (no git,
        no streaks, no escalation). This MUST be ``None`` and not ``{}``:
        ``_deps_satisfied``'s delivered-check arm only disables itself when
        the cache is exactly ``None`` — an empty dict would still activate
        the arm and withhold every dep carrying ``metadata.delivered_checks``
        (``cache.get(dep_id)`` is ``None``, not ``True`` → blocked).
        """
        if not self.config.delivered_checks.enabled:
            return None
        pending = [t for t in tasks if t.get('status') == 'pending']
        try:
            return dict(await sweep(pending, status_map, tasks_by_id, terminal_dep_records))
        except Exception:
            logger.warning(
                'Delivered-check gate sweep raised — degrading to fail-safe '
                'empty cache this tick',
                exc_info=True,
            )
            return {}

    async def _read_delivered_check_projection(
        self,
        pending_tasks: list[dict],
        status_map: dict[str, str],
        tasks_by_id: dict[str, dict],
        terminal_dep_records: dict[str, dict],
    ) -> Mapping[str, bool]:
        """The read-only sweep: the projection :meth:`_read_delivered_checks` evaluates."""
        sweep = await self._read_delivered_checks(pending_tasks, status_map, tasks_by_id, terminal_dep_records)
        return sweep.projection

    async def _phase_stamp_milestone(self, ctx: TickContext) -> object:
        """Stamp the frozen-once ``milestone_deps_satisfied_at`` anchor.

        Reads: ``ctx.tasks``, ``ctx.status_map``, ``ctx.tasks_by_id``,
        ``ctx.external_cache``, ``ctx.external_resolver_failed``,
        ``ctx.terminal_dep_records``. Writes: none on ctx (persists via
        ``_stamp_milestone_deps_satisfied``). For
        pending 'delayed' milestone tasks whose full (local + external)
        deps just became satisfied (task 2335 β). Placed after the
        external-dep cache phase so the anchor reflects the SAME complete
        dep evaluation the candidate loops below use, and before those
        loops so a task's gate state this tick is still governed by its
        pre-sweep snapshot (the stamp only becomes visible on the next
        tick's get_tasks). Always continues.
        """
        await self._stamp_milestone_deps_satisfied(
            ctx.tasks, ctx.status_map, ctx.tasks_by_id,
            external_status_cache=ctx.external_cache,
            external_resolver_failed=ctx.external_resolver_failed,
            terminal_dep_records=ctx.terminal_dep_records,
            deferred_terminal_deps=ctx.deferred_terminal_deps,
        )
        return _CONTINUE

    async def _phase_override_snapshot_gc(self, ctx: TickContext) -> object:
        """Load + GC this tick's priority-override snapshot.

        Reads: ``ctx.status_map``, ``ctx.tasks_by_id``. Writes:
        ``ctx.overrides``, and records a lapsed watchdog pin in the watchdog
        state (:meth:`_note_watchdog_pin_lapses`). Loads the override snapshot
        from the override store, then removes rows for tasks that are
        terminal/missing or whose TTL has elapsed, and watchdog pins of tasks
        no longer pending. Runs alongside the park_gc sweep so the
        rest of the tick sees post-GC state. Always continues.
        """
        read = self._read_overrides(ctx.status_map, ctx.tasks_by_id)
        ctx.overrides = self._apply_override_gc(read, ctx.status_map)
        return _CONTINUE

    def _read_overrides(
        self, status_map: Mapping[str, str], tasks_by_id: Mapping[str, dict],
    ) -> OverrideRead:
        """The read part of the override GC: the stored rows and their terminal-or-missing ids."""
        store = self._override_store
        rows = store.get_overrides(self._project_root) if store else {}
        if store is None or not rows:
            return OverrideRead(rows=rows)
        return OverrideRead(
            rows=rows,
            terminal_or_missing=frozenset(
                {tid for tid, st in status_map.items() if st in TERMINAL_STATUSES}
                | (set(rows) - set(tasks_by_id))
            ),
        )

    def _overrides_in_force(self, read: OverrideRead, status_map: Mapping[str, str]) -> dict[str, OverrideRow]:
        """The rows :meth:`_apply_override_gc` would leave, found without removing any (the picture's view)."""
        store = self._override_store
        if store is None or not read.rows:
            return dict(read.rows)
        return read.in_force(status_map, frozenset(store.expired_ids(self._project_root, self._wall_now())))

    def _apply_override_gc(
        self, read: OverrideRead, status_map: Mapping[str, str],
    ) -> dict[str, OverrideRow]:
        """The write part: ``clear_terminal`` on the read's terminal-or-missing ids, then the
        store-side watchdog release, the record of each lapsed watchdog pin
        (:meth:`_note_watchdog_pin_lapses`) and the TTL sweep; the rows the store still holds.

        The result follows what the store actually cleared or released, so a
        failed delete leaves its row in force exactly as before the split.
        """
        current = dict(read.rows)
        store = self._override_store
        if store is None or not current:
            return current
        if read.terminal_or_missing:
            for tid in store.clear_terminal(self._project_root, set(read.terminal_or_missing)):
                current.pop(tid, None)
        for tid in self._release_unpending_watchdog_pins(current, status_map):
            current.pop(tid)
        # TTL sweep on the same wall clock that stamps a watchdog pin's TTL.
        now = self._wall_now()
        self._note_watchdog_pin_lapses(store, current, status_map, now)
        for tid in store.clear_expired(self._project_root, now):
            current.pop(tid, None)
        return current

    def _note_watchdog_pin_lapses(
        self,
        store: OverrideStore,
        rows: Mapping[str, OverrideRow],
        status_map: Mapping[str, str],
        now: datetime,
    ) -> None:
        """Record as lapsed each watchdog pin whose TTL has run out at *now* with its task pending and not started (task 12331).

        Runs before the TTL sweep deletes those rows: a lapse recorded after the
        delete is lost for good if the process dies between the two, since
        re-eligibility never reads a row's absence.
        """
        unstarted_pins = {
            tid for tid, row in rows.items()
            if row.pinned and row.source is OverrideSource.STARVATION_WATCHDOG
            and status_map.get(tid) == 'pending' and tid not in self._dispatched
        }
        if unstarted_pins:
            self._watchdog_state.note_lapsed(
                [tid for tid in store.expired_ids(self._project_root, now) if tid in unstarted_pins],
                now,
            )

    async def _phase_reserve_now(self, ctx: TickContext) -> object:
        """Snapshot pre-short-circuit overrides, then reserve-now.

        Reads: ``ctx.overrides``, the ctx fields the park-hold predicate
        (:meth:`_park_hold_refusal`) reads, and ``ctx.effective_priorities``
        (parks install at, or an owner's lower-tier park is raised to, the
        effective tier).  Writes: ``ctx.overrides_for_diff`` (snapshot
        BEFORE the short-circuit below), then mutates ``ctx.overrides`` in
        place via the reserve-now short-circuit: every armed flag is
        consumed this tick.  reserve_now installs parks only for an owner
        the park-hold predicate accepts; any other owner is refused with
        ``reserve_now_refused`` {reason} and nothing installs (esc-6040-7
        D6, restoring task 1229's stated intent).  The parks then live as
        long as that predicate holds.  Always continues.
        """
        ctx.overrides_for_diff = dict(ctx.overrides)
        store = self._override_store
        if store is None:
            return _CONTINUE

        for rid, rrow in list(ctx.overrides.items()):
            if not rrow.reserve_now:
                continue
            refusal = self._park_hold_refusal(ctx, rid)
            if refusal is not None:
                self._consume_reserve_now(store, ctx, rid)
                if self.event_store:
                    self.event_store.emit(
                        EventType.reserve_now_refused,
                        task_id=rid,
                        data={'reason': refusal},
                    )
                continue
            r_task = ctx.tasks_by_id[rid]
            r_modules = self._get_modules(r_task)
            r_tier = ctx.tier_of(rid, r_task)
            # Consume the flag BEFORE installing parks.  The opposite order
            # risks a duplicate reserve_now_consumed event if the clear
            # fails after a successful install, whereas a re-run install
            # is harmless: ModuleLockTable.install_parks is idempotent per
            # owner.
            #
            # In-process exceptions from install_parks are handled separately:
            # the flag is restored via set_override so the next tick retries.
            self._consume_reserve_now(store, ctx, rid)
            try:
                installed, _evicted = self.lock_table.install_parks(
                    rid, r_modules, r_tier
                )
                if self.event_store and installed:
                    self.event_store.emit(
                        EventType.reserve_now_consumed,
                        task_id=rid,
                        data={'modules': installed, 'priority': r_tier},
                    )
            except Exception:
                logger.warning(
                    'reserve_now: install_parks failed for task %s; restoring reserve_now flag',
                    rid,
                    exc_info=True,
                )
                try:
                    store.set_override(self._project_root, rid, reserve_now=True)
                except Exception:
                    # Restore failed — the store still holds the consumed
                    # flag, and so does ctx.overrides, so the diff-layer
                    # does not fabricate a spurious priority_override_cleared
                    # event next tick.
                    logger.warning(
                        'reserve_now: failed to restore reserve_now flag for task %s',
                        rid,
                        exc_info=True,
                    )
                else:
                    ctx.overrides[rid] = rrow
        return _CONTINUE

    def _consume_reserve_now(self, store: OverrideStore, ctx: TickContext, rid: str) -> None:
        """Clear *rid*'s stored reserve_now flag and mirror it in ``ctx.overrides``.

        The in-memory mirror keeps this tick's diff-detection from re-emitting
        for the consumed flag.
        """
        store.clear_override(self._project_root, rid, field='reserve_now')
        ctx.overrides[rid] = replace(ctx.overrides[rid], reserve_now=False)

    async def _phase_override_diff(self, ctx: TickContext) -> object:
        """Diff-detect override changes and emit events.

        Reads: ``ctx.overrides_for_diff``, ``ctx.overrides``. Writes: none
        on ctx (mutates ``self._prev_overrides_snapshot`` /
        ``self._overrides_initialized``). Uses the pre-short-circuit
        override snapshot (``ctx.overrides_for_diff``) so reserve_now
        False→True transitions are visible even though the short-circuit
        already cleared the flag in ``ctx.overrides``. Skips the diff on
        the first tick after a scheduler restart (empty snapshot would
        emit spurious events for every pre-existing override) and seeds
        the snapshot so subsequent ticks diff correctly. Always continues.
        """
        if self._overrides_initialized:
            self._emit_override_diff_events(
                self._prev_overrides_snapshot, ctx.overrides_for_diff
            )
        else:
            self._overrides_initialized = True
        self._prev_overrides_snapshot = dict(ctx.overrides)
        return _CONTINUE

    async def _phase_compute_priorities(self, ctx: TickContext) -> object:
        """Build reverse index + compute effective priorities + CPM counts.

        Reads: ``ctx.tasks``, ``ctx.overrides``, ``ctx.tasks_by_id``,
        ``ctx.status_map``. Writes: ``ctx.effective_priorities``,
        ``ctx.transitive_counts``. Computed once per tick (O(N+E)).
        Always continues.
        """
        read = self._read_priorities(ctx.tasks, ctx.tasks_by_id, ctx.status_map, ctx.overrides)
        self._last_effective_priorities = dict(read.effective_priorities)
        self._lookup_pins.adopt(ctx.overrides)
        ctx.effective_priorities = dict(read.effective_priorities)
        ctx.transitive_counts = dict(read.transitive_counts)
        return _CONTINUE

    def _read_priorities(
        self,
        tasks: list[dict],
        tasks_by_id: dict[str, dict],
        status_map: dict[str, str],
        overrides: Mapping[str, OverrideRow],
    ) -> PriorityRead:
        """The read part of the tier step: effective tiers (inheritance plus boosts) and CPM counts."""
        reverse_index = self._build_reverse_index(tasks)
        override_boosts = {tid: row.boost_tier for tid, row in overrides.items() if row.boost_tier}
        return PriorityRead(
            effective_priorities=self._compute_effective_priorities(
                tasks_by_id, reverse_index, status_map,
                override_boosts=override_boosts or None,
            ),
            transitive_counts=self._compute_transitive_counts(tasks_by_id, reverse_index, status_map),
        )

    async def _phase_build_candidates(self, ctx: TickContext) -> object:
        """Filter tasks to dispatch-eligible candidates.

        Reads: ``ctx.tasks``, ``ctx.status_map``, ``ctx.tasks_by_id``,
        ``ctx.external_cache``, ``ctx.external_resolver_failed``,
        ``ctx.delivered_check_cache``. Writes:
        ``ctx.candidates``, ``ctx.candidate_signals``, ``ctx.reserve_holds``.
        Filters to pending
        tasks whose deps are all done and that aren't dispatched or in
        their post-requeue cooldown window. ``_dispatch_eligibility``
        encapsulates all gates; the pin-dispatch loop calls it
        too, and the timed-gate and scored loops read these candidates, so
        every dispatch path applies the same gates (single source of
        truth). A task ``ctx.scope``
        does not admit is dropped first. Always continues.
        """
        candidates: list[dict] = []
        candidate_signals: dict[str, str | None] = {}
        for t in ctx.tasks:
            tid_str = str(t.get('id', ''))
            if not tid_str or not ctx.scope.admits(t):
                continue
            verdict = self._tick_eligibility(ctx, t, tid_str)
            if not verdict.eligible:
                continue
            signal_label = verdict.signal
            # signal_label is stashed and reused at the dispatch arm site so
            # _dispatch_cooldown_signal is not called a second time.
            # Note: cooldown-suppressed tasks intentionally bypass the fairness
            # skip-bookkeeping machinery for the duration of the settle window.
            # They are invisible to skip counters and parking logic until the
            # window elapses, at which point they re-enter the normal candidate
            # pool and can accumulate skips like any other task.
            candidates.append(t)
            candidate_signals[tid_str] = signal_label
        ctx.candidates = candidates
        ctx.candidate_signals = candidate_signals
        return _CONTINUE

    async def _phase_landed_outbox_gate(self, ctx: TickContext) -> object:
        """Landed-outbox consult-before-dispatch gate.

        Reads: ``ctx.candidates``, ``ctx.reserve_holds``. Writes:
        ``ctx.gated_ids``. Consulted once per candidate, and per task the
        allowance reserve held (which waits for dispatch only, never for its
        landed merge to be driven to done), here, BEFORE the starvation
        watchdog and every dispatch loop, so a single ``gated_ids`` set is
        honored by all of them. A gated task's merge already landed on main
        and is being driven to done inline by the injected hook.
        ``ctx.candidates`` is left unfiltered: ``_phase_already_landed_gate``
        consults the same list and then filters by the union.
        ``_consult_landed_outbox`` is a TOTAL function (fails open
        per-candidate on hook error) — no outer try/except needed here.
        Always continues.
        """
        ctx.gated_ids = await self._consult_landed_outbox(
            [str(t.get('id', '')) for t in ctx.landed_consult_tasks()]
        )
        return _CONTINUE

    async def _phase_already_landed_gate(self, ctx: TickContext) -> object:
        """Already-landed consult-before-dispatch gate, then the gated filter.

        Reads: ``ctx.candidates``, ``ctx.reserve_holds``, ``ctx.gated_ids``.
        Writes: ``ctx.gated_ids`` (unioned), ``ctx.candidates`` (filtered).
        Consults the same task list ``_phase_landed_outbox_gate`` saw,
        outbox-gated candidates and reserve-held tasks included, so
        splitting the two consults into separate phases changes only their
        timing visibility in
        ``scheduler_tick.phases``. ``_consult_already_landed`` is a TOTAL
        function — no outer try/except needed here. Always continues.
        """
        # Already-landed pre-dispatch gate (task 2313) — consulted immediately
        # after the landed-outbox gate and unioned into the SAME gated_ids
        # set, so the candidate filter below (read by the timed-gate and
        # scored loops) and the pin loop honor a single source of truth (mirrors the _consult_landed_outbox
        # / gated_ids pattern verbatim). Catches out-of-band landings
        # (ancestry / merge-marker / content-equivalence) that never passed
        # through this orchestrator's own merge queue.
        ctx.gated_ids |= await self._consult_already_landed(ctx.landed_consult_tasks())
        if ctx.gated_ids:
            ctx.candidates = [
                t for t in ctx.candidates
                if str(t.get('id', '')) not in ctx.gated_ids
            ]
        return _CONTINUE

    async def _phase_starvation(self, ctx: TickContext) -> object:
        """Starvation watchdog pass over dispatch-eligible candidates.

        Reads: ``ctx``. Writes: none on ctx (side-effecting
        scan; may emit escalation callbacks). Runs once per tick, wrapped
        in try/except so a watchdog/callback failure can NEVER abort the
        tick or gate dispatch (PROPERTY 1 — mirrors the
        ``_apply_external_dep_policy`` wrapper). Always continues.
        """
        try:
            await self._apply_starvation_watchdog(ctx)
        except Exception:
            logger.warning(
                'Starvation watchdog pass raised — continuing tick normally',
                exc_info=True,
            )
        return _CONTINUE

    async def _phase_empty_candidate_gate(self, ctx: TickContext) -> object:
        """End the tick now if no candidates survived the gates.

        Reads: ``ctx.candidates``. Writes: none. Kept as a distinct phase
        (rather than folded into ``_phase_starvation`` or
        ``_phase_psi_gate``) to preserve the "empty check BEFORE the PSI
        sample is read" contract — an idle tick never pays for a PSI read.
        Terminal only on the empty path.
        """
        if not ctx.candidates:
            return TickOutcome(None)
        return _CONTINUE

    async def _phase_psi_gate(self, ctx: TickContext) -> object:
        """Dispatch-admission gate (task 2328, DA3 of PRD
        docs/prds/dispatch-admission-load-cap.md).

        Reads: none on ctx. Writes: ``ctx.psi_hold``. Computed ONCE per
        tick, before every dispatch loop (pinned, timed-gate, scored), so a
        single hold decision governs all three (DA-D5 parity) and ``len(self._dispatched)``
        is read before this tick's own dispatch can mutate it (stable floor
        comparison). Runs after the empty-candidate short-circuit so an idle
        tick never pays for a PSI read. Always continues.

        A degraded load component never holds: ``saturated()`` treats its
        arm as inert (every arm, when host PSI is unreadable — DA-D6). The
        loud operator signal is ``_warn_psi_degradations``.
        """
        cfg_psi = self.config.psi_admission
        hold: PsiHold | None = None
        if cfg_psi.enabled:
            psi_sample = self._read_psi_sample()
            self._warn_psi_degradations(_psi_degradations(psi_sample, cfg_psi))
            hold = self._psi_hold(psi_sample)
        ctx.psi_hold = hold
        return _CONTINUE

    def _psi_hold(self, sample: PsiSample) -> PsiHold | None:
        """The admission hold *sample* imposes: saturated, with in-flight at or above the floor. A READ."""
        cfg_psi = self.config.psi_admission
        in_flight = len(self._dispatched)
        if not (sample.saturated(cfg_psi) and in_flight >= cfg_psi.min_inflight_floor):
            return None
        return PsiHold(
            metric=sample.tripping_metric(cfg_psi),
            sample=sample,
            in_flight=in_flight,
            floor=cfg_psi.min_inflight_floor,
        )

    def _warn_psi_degradations(self, degraded: Mapping[str, str]) -> None:
        """WARN once, naming every degraded component, when any of them is
        due — not reported within the rate-limit window.

        Each component keeps its own window: one that newly degrades (host PSI
        failing while the runqueue arm is already inert) is reported at once,
        and one that flaps is reported at most once per window.
        """
        now = self._time_source()
        logged_at = self._psi_degradation_logged_at
        if not any(
            now - logged_at.get(component, -math.inf) >= _DISPATCH_DEFERRED_LOG_SECS
            for component in degraded
        ):
            return
        logger.warning(
            'Dispatch-admission gate: load component unreadable — %s',
            '; '.join(degraded.values()),
        )
        logged_at.update(dict.fromkeys(degraded, now))

    def _note_heavy_deferral(
        self, ctx: TickContext, hold: PsiHold, deferred_task_id: str
    ) -> None:
        """Emit dispatch_deferred + a rate-limited WARNING for the FIRST
        heavy candidate skipped this tick.

        Per-tick dedup lives on ``ctx.dispatch_deferred_emitted`` (promoted
        from a ``nonlocal`` closure variable so ``_phase_select_pins``,
        ``_phase_select_timed_gates`` and ``_phase_select_scored`` — separate
        phase methods — share the SAME once-per-tick decision/event).
        """
        if ctx.dispatch_deferred_emitted:
            return
        ctx.dispatch_deferred_emitted = True
        if self.event_store:
            self.event_store.emit(
                EventType.dispatch_deferred,
                task_id=deferred_task_id,
                data={
                    'metric': hold.metric,
                    'in_flight': hold.in_flight,
                    'floor': hold.floor,
                    'sample': asdict(hold.sample),
                },
            )
        _now = self._time_source()
        if _now - self._last_dispatch_deferred_log >= _DISPATCH_DEFERRED_LOG_SECS:
            logger.warning(
                'Dispatch-admission gate: deferring heavy task %s — '
                'PSI %s tripped (in_flight=%d, floor=%d)',
                deferred_task_id,
                hold.metric,
                hold.in_flight,
                hold.floor,
            )
            self._last_dispatch_deferred_log = _now

    async def _phase_select_pins(self, ctx: TickContext) -> object:
        """Pin-dispatch — try pinned tasks in pin_order ASC before scoring.

        Reads: ``ctx.overrides``, ``ctx.tasks_by_id``, ``ctx.status_map``,
        ``ctx.external_cache``, ``ctx.external_resolver_failed``,
        ``ctx.delivered_check_cache``, ``ctx.gated_ids``, ``ctx.psi_hold``,
        ``ctx.effective_priorities``.
        Writes: none on ctx (dispatch bookkeeping lives on ``self``).
        Pinned candidates bypass scoring entirely but still respect lock
        availability and eligibility checks (status, deps, cooldown).  A pin
        never ACCRUES a skip count from this loop, but a pin dispatch settles
        whatever it earned as a scored candidate
        (``_settle_fairness_on_dispatch``).

        On a lock conflict the loop falls through to the next pin.  The first
        ``pin_reservation_max_active`` lock-blocked, non-deterministic pins
        are HEADS: each reserves its modules at its pin rank through
        :meth:`_complete_parks` (task 6040), inline, so a later pin or scored
        candidate this tick cannot take a module the head is waiting for.
        This is the bounded exception described in
        ``orchestrator/pin_reservation.py``'s module docstring.
        :meth:`_bound_pin_reservations` enforces that bound at phase start
        (so a PSI-held tick still applies it) and after each head reserves.
        A pin the PSI hold defers keeps the reservation that bound left it,
        so it still counts as a head: an exempt pin behind it then never
        reserves only to be displaced in the same tick.
        Every lock-blocked pin also reports ``pin_blocked``
        (:meth:`_note_pin_blocked`).  With ``pin_reservations_enabled`` off, a
        blocked pin neither reserves nor reports, as before task 6040.
        Returns ``TickOutcome(TaskAssignment)`` on a successful dispatch,
        else ``_CONTINUE`` to fall through to the timed-gate and scored loops.
        The dispatched row is the store's row re-read after the claim
        (:meth:`_confirm_claim`): a pin the store no longer holds dispatchable
        is skipped, not lock-blocked, and an unreadable store ends the tick.

        A tick restricted to a scope other than ANY skips this phase, so it
        neither dispatches a pin the scope does not admit nor releases pin
        reservations; an admitted pinned task dispatches through
        ``_phase_select_scored`` as an ordinary candidate.
        """
        if not self._override_store or ctx.scope is not DispatchScope.ANY:
            return _CONTINUE
        queue = self._pin_queue(ctx)
        reservable = tuple(
            pin.task_id for pin in queue if not self.is_deterministic(pin.task)
        )
        self._pin_blocked.retain(pin.task_id for pin in queue)
        self._bound_pin_reservations(ctx, reservable)
        heads = 0
        for pin in queue:
            if pin.task_id in self._dispatched:
                # Started since the queue was built, while a pin's confirmation
                # suspended this loop: not lock-blocked (invariant 11).
                continue
            if ctx.psi_hold and not self._exempt_from_psi_hold(pin.task):
                # Dispatch-admission gate (task 2328, DA3/DA-D5): a pin
                # doesn't reduce host load, so a pinned candidate is deferred
                # exactly like a scored one (see `_exempt_from_psi_hold`).
                # ctx.psi_hold and _note_heavy_deferral are the SAME
                # once-per-tick decision/helper the timed-gate and scored
                # loops use, so every loop shares one hold and one event.
                self._note_heavy_deferral(ctx, ctx.psi_hold, pin.task_id)
                if self.lock_table.reservation_source(pin.task_id) is ReservationSource.PIN:
                    heads += 1
                continue
            modules = self._get_modules(pin.task)
            if self._claim(pin.task_id, modules):
                match await self._confirm_claim(ctx, pin.task_id, pin.task):
                    case _DispatchRefusal.UNREADABLE:
                        return TickOutcome(None)
                    case _DispatchRefusal.NO_LONGER_DISPATCHABLE:
                        continue
                    case _ConfirmedClaim() as winner:
                        await self._settle_dispatch(
                            pin.task_id, modules, tier=pin.tier, signal=winner.signal,
                        )
                        return await self._finish_dispatch(
                            pin.task_id, winner.task, modules, tier=pin.tier,
                        )
            if not self.config.pin_reservations_enabled:
                continue
            is_head = (
                pin.task_id in reservable
                and heads < self.config.pin_reservation_max_active
            )
            self._note_pin_blocked(pin, modules, head=is_head)
            if is_head:
                heads += 1
                self._complete_parks(
                    pin.task_id,
                    modules,
                    PinOrder(pin.pin_order),
                    skip_count=self._skip_count.get(pin.task_id, 0),
                )
                self._bound_pin_reservations(ctx, reservable)
        return _CONTINUE

    async def _phase_select_timed_gates(self, ctx: TickContext) -> object:
        """Dispatch the oldest open timed gate (orchestrator/timed_gates.py) ahead of scoring.

        Reads: ``ctx.candidates``, ``ctx.effective_priorities``,
        ``ctx.candidate_signals``, ``ctx.psi_hold``.  Every candidate already
        passed :meth:`_eligible_for_dispatch`, so each one's milestone is open.
        The PSI hold applies through :meth:`_exempt_from_psi_hold`, as in the
        pin and scored loops; a timed gate is deterministic, so today it is
        exempt (DA-D4) and holds no module lock.  Runs after the pins, so an
        operator pin still goes first.  Ends the tick only when it dispatches
        the store's row re-read after the claim (:meth:`_confirm_claim`), or
        when that re-read fails; otherwise returns ``_CONTINUE``.
        """
        for task in timed_gates(ctx.candidates):
            tid = str(task.get('id', ''))
            if tid in ctx.dropped_at_confirmation:
                continue
            if ctx.psi_hold and not self._exempt_from_psi_hold(task):
                self._note_heavy_deferral(ctx, ctx.psi_hold, tid)
                continue
            modules = self._get_modules(task)
            if not self._claim(tid, modules):
                continue
            match await self._confirm_claim(ctx, tid, task):
                case _DispatchRefusal.UNREADABLE:
                    return TickOutcome(None)
                case _DispatchRefusal.NO_LONGER_DISPATCHABLE:
                    continue
                case _ConfirmedClaim() as winner:
                    tier = ctx.tier_of(tid, task)
                    await self._settle_dispatch(tid, modules, tier=tier, signal=winner.signal)
                    return await self._finish_dispatch(tid, winner.task, modules, tier=tier)
        return _CONTINUE

    def _note_pin_blocked(
        self, pin: _PinCandidate, modules: list[str], *, head: bool
    ) -> None:
        """Emit ``pin_blocked`` for a lock-blocked *pin* when its cadence is due.

        Called before a head reserves, so ``blockers`` names exactly what
        refused this acquire (:meth:`ModuleLockTable.blockers`), never the
        pin's own new reservation.  Due on the transition into blocked, then
        once per ``pin_blocked_emit_interval_secs``, read at tick time.
        """
        if not self._pin_blocked.due(
            pin.task_id,
            now=self._time_source(),
            interval=self.config.pin_blocked_emit_interval_secs,
        ):
            return
        blockers = self.lock_table.blockers(pin.task_id, modules)
        if self.event_store:
            self.event_store.emit(
                EventType.pin_blocked,
                task_id=pin.task_id,
                data={
                    'task_id': pin.task_id,
                    'pin_order': pin.pin_order,
                    'head': head,
                    'blockers': [blocker.as_payload() for blocker in blockers],
                },
            )

    def _bound_pin_reservations(
        self, ctx: TickContext, reservable: Sequence[str]
    ) -> None:
        """Release every pin reservation the pin phase no longer keeps.

        *reservable* lists the non-deterministic pin-queue entries in queue
        order.  The kept owners are the first ``pin_reservation_max_active``
        reservation owners in that order — none when the kill switch is off.
        Every other pin owner loses its pin reservation through
        :meth:`_expire_parks`, with its :func:`pin_release_reason`.  Only the
        pin entries go: the owner's fairness parks stay where they were, and
        an owner whose skips have earned fairness parks completes them at once
        (:meth:`_complete_earned_fairness_parks`).

        Order inside the loop is safe: when a head reserves, every reservable
        pin ahead of it in the queue has already been tried this tick, so the
        cap keeps this tick's heads first, and a displaced pin is outranked by
        the head's pin rank on every key they share.  (Pins with no stored
        pin_order tie at one rank, and tied pins resolve by the park key's id
        tie-break, so only a head whose id follows the displaced pin's
        waits for its next completion on the shared key.)  Owners that fail the park-hold predicate
        (:meth:`_park_hold_refusal`) lost every park, pin entries included, in
        park GC earlier in the tick; completion runs only for an owner that
        is still a dispatch candidate.
        """
        owners = self.lock_table.snapshot_pin_reservations()
        if not owners:
            return
        enabled = self.config.pin_reservations_enabled
        cap = self.config.pin_reservation_max_active if enabled else 0
        kept = [owner for owner in reservable if owner in owners][:cap]
        released = sorted(owners.keys() - set(kept))
        if not released:
            return

        def _release_reason(owner: str) -> str | None:
            if owner not in released:
                return None
            row = ctx.overrides.get(owner)
            task = ctx.tasks_by_id.get(owner)
            return pin_release_reason(
                enabled=enabled,
                reservable=owner in reservable,
                pinned=row is not None and row.pinned,
                gated=owner in ctx.gated_ids,
                deterministic=task is not None and self.is_deterministic(task),
            )

        self._expire_parks(_release_reason, source=ReservationSource.PIN)
        for owner in released:
            self._complete_earned_fairness_parks(ctx, owner)

    def _complete_earned_fairness_parks(self, ctx: TickContext, task_id: str) -> None:
        """Apply the fairness completion rule to a just-released pin owner.

        While a pin reservation covered a module, the owner's top-skips parked
        nothing more there: the pin entry already covered it
        (:meth:`ModuleLockTable.unparked_modules`).  Once the pin reservation
        is gone, an owner that is still a dispatch candidate this tick
        (:meth:`_dispatch_candidacy`) and whose skip count has reached its
        tier's threshold completes those fairness parks now, through the
        ordinary rule, rather than leaving the modules open until it is next
        top-skipped.  An owner below the threshold, or no dispatch candidate,
        is left alone: no later skip would park for a non-candidate either
        (esc-6040-7 D5).  The gate is candidacy, not the release reason,
        which is first-match and can read ``unpinned`` or
        ``pin_reservations_disabled`` for an ineligible owner.
        """
        candidate, _signal = self._dispatch_candidacy(ctx, task_id)
        if not candidate:
            return
        task = ctx.tasks_by_id[task_id]
        tier = ctx.tier_of(task_id, task)
        skip_count = self._skip_count.get(task_id, 0)
        if skip_count < self.config.fairness.skip_threshold_for(tier):
            return
        self._complete_parks(task_id, self._get_modules(task), tier, skip_count=skip_count)

    def _dispatch_candidacy(self, ctx: TickContext, tid: str) -> tuple[bool, str | None]:
        """Whether *tid* is a dispatch candidate this tick, with its cooldown signal.

        A candidate is in ``ctx.tasks_by_id``, passes
        :meth:`_eligible_for_dispatch` with this tick's caches (the same
        helper as the scored loop, so a new gate reaches every path) and is
        not landed-outbox gated.
        """
        task = ctx.tasks_by_id.get(tid)
        if task is None:
            return False, None
        verdict = self._tick_eligibility(ctx, task, tid)
        if not verdict.eligible:
            return False, None
        signal = verdict.signal
        if tid in ctx.gated_ids:
            # Landed-outbox gate (task 2156, SD-1/B5): this task's merge
            # already landed on main and is being driven to done inline —
            # skip it here too so the pin paths and the scored loop share
            # the one gated_ids source of truth.
            return False, None
        return True, signal

    def _tick_eligibility(self, ctx: TickContext, task: dict, tid: str) -> DispatchEligibility:
        """:meth:`_dispatch_eligibility` with this tick's caches; a reserve hold is recorded in ``ctx.reserve_holds``."""
        verdict = self._dispatch_eligibility(
            task, tid, ctx.status_map, ctx.tasks_by_id,
            external_status_cache=ctx.external_cache,
            external_resolver_failed=ctx.external_resolver_failed,
            delivered_check_cache=ctx.delivered_check_cache,
            terminal_dep_records=ctx.terminal_dep_records,
            deferred_terminal_deps=ctx.deferred_terminal_deps,
        )
        if verdict.reserve_hold is not None:
            ctx.reserve_holds[tid] = verdict.reserve_hold
        return verdict

    def _pin_queue(self, ctx: TickContext) -> list[_PinCandidate]:
        """Pinned tasks that may dispatch this tick, in pin_order ASC.

        A pin is queued when its override row is pinned and its task is a
        dispatch candidate (:meth:`_dispatch_candidacy`).  A row with no
        stored pin_order counts as 0; ties keep the override store's row
        order, as they did before task 6040.  This order is the only one the
        pin phase uses: it picks the heads and the reservations the cap
        keeps.
        """
        queue: list[_PinCandidate] = []
        for tid, row in ctx.overrides.items():
            if not row.pinned:
                continue
            candidate, signal = self._dispatch_candidacy(ctx, tid)
            if not candidate:
                continue
            task = ctx.tasks_by_id[tid]
            queue.append(_PinCandidate(
                task_id=tid,
                task=task,
                pin_order=row.pin_order if row.pin_order is not None else 0,
                tier=ctx.tier_of(tid, task),
                signal=signal,
            ))
        return sorted(queue, key=lambda pin: pin.pin_order)

    async def _settle_dispatch(
        self, task_id: str, modules: list[str], *, tier: str, signal: str | None,
    ) -> None:
        """First half of every dispatch: settle *task_id*'s per-task state once its :meth:`_claim` succeeded.

        Every dispatch path (pin, timed gate, scored) calls this and then
        :meth:`_finish_dispatch`; the scored path runs its own top bump and
        backfill-grant record in between.
        """
        # Starvation-watchdog settle (tasks 1880, 3821), wrapped so a
        # failure can NEVER abort a successful dispatch (PROPERTY 1).
        try:
            await self._settle_starvation_on_dispatch(task_id)
        except Exception:
            logger.warning(
                'Starvation watchdog resolve for task_id=%s raised — '
                'dispatch continues normally',
                task_id,
                exc_info=True,
            )
        # Arm the cooldown gate only for signal-bearing dispatches.  A steward
        # signal that arrives after a signal-free dispatch does not
        # retroactively suppress re-dispatch, which bounds _last_dispatch_at.
        if signal is not None:
            self._last_dispatch_at[task_id] = self._time_source()
        self._dispatched_priority[task_id] = tier
        self._settle_fairness_on_dispatch(task_id, modules, tier)

    async def _finish_dispatch(
        self, task_id: str, task: dict, modules: list[str], *, tier: str,
    ) -> TickOutcome:
        """Second half of every dispatch: announce it, snapshot, and end the tick."""
        self._emit_lock_event(
            EventType.lock_acquired,
            task_id=task_id,
            modules=modules,
            priority=tier,
        )
        await self._write_snapshot_best_effort()
        return TickOutcome(TaskAssignment(task_id=task_id, task=task, modules=modules))

    def _note_anchor_coverage(self, task_ids: list[str], readings: list[AnchorReading]) -> bool:
        """Run the tick's arming gate and deliver its verdict: the event, then any L1."""
        verdict = self._anchor_gate.observe(
            task_ids, readings, threshold=self.config.scoring.new_scoring_min_anchor_coverage,
        )
        if verdict.coverage_low is not None and self.event_store:
            self.event_store.emit(
                EventType.scoring_anchor_coverage_low, task_id=None, data=asdict(verdict.coverage_low),
            )
        if verdict.escalation is not None:
            file_sentinel_l1(self.escalation_queue, verdict.escalation)
        return verdict.armed

    def _load_work_product(self, store: EventStore) -> WorkProductSnapshot:
        """Git's task branches plus the restart-safe zero-progress gate, on a worker thread (PRD C3).

        The gate is read strictly: an unreadable store fails the refresh, which
        withdraws all credit, rather than reading as "no task ever stalled".
        """
        stalled = task_ids_with_event(store.db_path, EventType.zero_progress_requeue)
        return WorkProductSnapshot(branches=self._branch_work_reader(), zero_progress=stalled)

    def _poll_work_product(self) -> None:
        """Start a continuity-probe refresh when one is due; with no event store there is no gate to read."""
        store = self.event_store
        if store is None:
            return
        self.work_product.poll(partial(self._load_work_product, store))

    def _score_candidates(self, ctx: TickContext) -> list[tuple[float, str, dict, str]]:
        """Score every candidate of the tick, best first, as ``(score, task_id, task, tier)``.

        Precondition: ``ctx.candidates`` is non-empty — an empty tick ends in
        an earlier phase.

        The I-6 arming gate decides the formula for the WHOLE tick: when the
        share of candidates with a usable ``pending_since`` anchor reaches
        ``scoring.new_scoring_min_anchor_coverage``, every candidate scores on
        C2; otherwise every candidate scores on the legacy formula, so one
        tick's ordering always comes from one comparable scale.
        """
        now = self._wall_now()
        task_ids = [str(t.get('id', '')) for t in ctx.candidates]
        readings = [read_pending_age(t, now) for t in ctx.candidates]
        armed = self._note_anchor_coverage(task_ids, readings)
        work, now_ts = self.work_product.snapshot, now.timestamp()
        max_age = self.config.scoring.continuity_credit_max_age_secs

        scored: list[tuple[float, str, dict, str]] = []
        for tid, t, reading in zip(task_ids, ctx.candidates, readings, strict=True):
            pri = ctx.tier_of(tid, t)
            transitive = ctx.transitive_counts.get(tid, 0)
            if armed:
                score = self._compute_score(
                    pri,
                    age_secs=reading.age_secs,
                    transitive_count=transitive,
                    has_work_product=work.has_work_product(tid, now=now_ts, max_age_secs=max_age),
                )
            else:
                score = self._compute_score_legacy(pri, self.age_anchors.age(tid, ctx.max_id), transitive)
            scored.append((score, tid, t, pri))

        scored.sort(key=lambda entry: (-entry[0], *id_tie_break(entry[1])))
        return scored

    async def _phase_select_scored(self, ctx: TickContext) -> object:
        """Score each candidate and dispatch the best available.

        First starts a continuity-probe refresh when one is due, never waiting
        on it.  Reads: ``ctx.candidates``, ``ctx.effective_priorities``,
        ``ctx.max_id``, ``ctx.transitive_counts``, ``ctx.psi_hold``,
        ``ctx.candidate_signals``. Writes: none on ctx (dispatch
        bookkeeping lives on ``self``). ALWAYS terminal — returns
        ``TickOutcome(TaskAssignment)`` on a successful dispatch, or
        ``TickOutcome(None)`` once the loop is exhausted with no acquire
        (the top candidate's skip counter is bumped either way it is
        passed over, unless confirmation dropped it). When every candidate
        was started since the ready list was built it returns
        ``TickOutcome(None)`` at once, bumping no skip and writing no
        snapshot. Higher score wins; equal scores dispatch the numerically
        smaller (older) id first, and non-numeric ids after every numeric
        one, in string order.

        The dispatched row is the store's row, re-read after the claim
        (:meth:`_confirm_claim`): a winner the store no longer holds
        dispatchable is dropped and the scan moves on, and an unreadable
        store ends the tick with nothing dispatched.
        """
        self._poll_work_product()
        # A scoped tick's candidates are filtered (task 8480), so only an ANY
        # tick can tell that a task has left candidacy.
        if ctx.scope is DispatchScope.ANY:
            self._park_refusals.retain(str(t.get('id', '')) for t in ctx.candidates)
        # A task started since the ready list was built (by a claim that ran
        # while this pass was suspended) is neither claimed, counted as
        # refused, nor passed over as the top (invariant 11).  It holds per
        # iteration below too: confirming a winner (_confirm_claim) can
        # suspend the scan.  A pin or timed gate the store refused earlier
        # this tick is not claimed and re-read a second time.
        scored = [
            entry for entry in self._score_candidates(ctx)
            if entry[1] not in self._dispatched and entry[1] not in ctx.dropped_at_confirmation
        ]
        if not scored:
            return TickOutcome(None)

        # DEBUG: log the top 3 so α/β tuning is post-hoc diagnosable.
        if logger.isEnabledFor(logging.DEBUG):
            top3 = scored[:3]
            logger.debug(
                'acquire_next top candidates: %s',
                [
                    {
                        'id': e[1],
                        'score': round(e[0], 2),
                        'pri': e[3],
                    }
                    for e in top3
                ],
            )

        # Strict top is the highest-scoring eligible candidate.  We track it
        # for fairness bookkeeping (skip counter / park installation).
        top_score, top_id, top_task, top_pri = scored[0]
        top_modules = self._get_modules(top_task)

        # One scan, one memo for admission's read-only inputs (task 3823 /
        # PRD C7).  Park and hold state does not move between the loop's
        # awaits, so every candidate would otherwise re-derive an identical
        # park map and identical per-owner assembly delays.  Nulled in the
        # ``finally`` so a dispatch ``return`` from inside the loop cannot leak
        # a stale gap into the next tick — the memo must never outlive the
        # state it read.
        self._backfill_scan_cache = _BackfillScanCache()
        # Candidates refused their locks above this scan's winner, for the
        # starvation watchdog's lock_refused gate.  PSI-deferred candidates
        # never tried, and a scan with no winner credits nobody.
        refused: list[str] = []
        try:
            for _score, task_id, task, pri in scored:
                if task_id in self._dispatched:
                    continue
                if ctx.psi_hold and not self._exempt_from_psi_hold(task):
                    # Dispatch-admission gate (DA3): a per-candidate `continue`,
                    # so exempt candidates ranked behind this one (see
                    # `_exempt_from_psi_hold`) still get a turn.
                    self._note_heavy_deferral(ctx, ctx.psi_hold, task_id)
                    continue
                modules = self._get_modules(task)
                acquired = self._claim(task_id, modules)
                grant: _BackfillGrant | None = None
                if not acquired:
                    # EASY-backfill (task 3823 / PRD C7): this candidate may be
                    # blocked only by another task's PARK, in front of a gap that
                    # park is provably still waiting on.  If so, retry ignoring
                    # exactly those owners' parks.
                    #
                    # The SECOND try_acquire — not the admission predicate — is the
                    # acting basis (INV-3).  ``admitted_parks`` is scoped to the
                    # park gate alone; the held-lock limit gate is untouched and is
                    # re-evaluated here on live state.  So admission being wrong
                    # costs one failed acquire, never a double-held module, and a
                    # grant that does not become a dispatch is discarded rather
                    # than recorded as a borrow that never happened.
                    grant = self._backfill_admission(task_id, task, modules)
                    if grant is not None:
                        acquired = self._claim(
                            task_id, modules, admitted_parks=frozenset(grant.park_owners)
                        )
                        if not acquired:
                            grant = None
                if not acquired:
                    refused.append(task_id)
                    self._note_park_refusal(ctx, task_id, modules, pri)
                    continue
                match await self._confirm_claim(ctx, task_id, task):
                    case _DispatchRefusal.UNREADABLE:
                        return TickOutcome(None)
                    case _DispatchRefusal.NO_LONGER_DISPATCHABLE:
                        # A grant that does not become a dispatch is discarded.
                        # The confirmation suspended the scan, so holds and
                        # parks may have moved: the memo starts over.
                        self._backfill_scan_cache = _BackfillScanCache()
                    case _ConfirmedClaim() as winner:
                        self._watchdog_state.note_scan(refused)
                        # Settle the winner BEFORE bumping a passed-over top: the
                        # winner's own park would otherwise block the top's install.
                        await self._settle_dispatch(task_id, modules, tier=pri, signal=winner.signal)
                        if task_id != top_id:
                            self._bump_passed_over_top(
                                top_id, top_modules, top_pri, dropped=ctx.dropped_at_confirmation,
                            )
                        if grant is not None:
                            self._record_backfill_grant(grant)
                        return await self._finish_dispatch(task_id, winner.task, modules, tier=pri)
        finally:
            self._backfill_scan_cache = None

        # Loop exhausted with no dispatch — top candidate was also skipped.
        self._bump_passed_over_top(top_id, top_modules, top_pri, dropped=ctx.dropped_at_confirmation)
        await self._write_snapshot_best_effort()
        return TickOutcome(None)

    def _bump_passed_over_top(
        self, top_id: str, top_modules: list[str], top_pri: str, *, dropped: Collection[str],
    ) -> None:
        """Bump the scan's top as passed over, unless confirmation *dropped* it or it was started meanwhile (invariant 11)."""
        if top_id in dropped or top_id in self._dispatched:
            return
        self._bump_skip_and_maybe_park(top_id, top_modules, top_pri)

    def _claim(
        self, task_id: str, modules: list[str], *, admitted_parks: frozenset[str] = frozenset(),
    ) -> bool:
        """The ordinary claim: refuse a started task, else take its keys and mark it started.

        One synchronous step, so nothing can start the task between the check
        and the mark (invariant 11, PRD §5.4 "Never started twice"); the lock
        table alone cannot refuse, since it admits a requester's own holds.
        """
        if task_id in self._dispatched:
            return False
        if not self.lock_table.try_acquire(task_id, modules, admitted_parks=admitted_parks):
            return False
        self._dispatched.add(task_id)
        self._restored_holds.discard(task_id)
        return True

    def _unclaim(self, task_id: str) -> None:
        """Undo a :meth:`_claim` that never became a dispatch: free its keys and its started mark.

        Emits no lock event, since no ``lock_acquired`` was emitted for the
        claim, and arms no cooldown.  The keys go through
        ``lock_table.withdraw_acquire``, which also drops a keyless gate's
        entry and leaves a successor relation in force, since
        ``lock_table.release`` is reserved to :meth:`release`
        (orchestrator/tests/test_lock_release_single_writer_guard.py).
        """
        self.lock_table.withdraw_acquire(task_id)
        self._dispatched.discard(task_id)

    async def _confirm_claim(
        self, ctx: TickContext, task_id: str, snapshot_row: dict,
    ) -> _ConfirmedClaim | _DispatchRefusal:
        """Re-read a claimed winner from the store and re-run its dispatch gates on that row.

        The tick's snapshot can be minutes old by the claim (task 11430), so
        a write that landed since (a new dependency, a gate stamp, a status
        change) must be seen before dispatch.  The claim outlives this call
        only when the winner is confirmed: a refused winner is unclaimed, and
        so is one whose confirmation raised or was cancelled.  A winner the
        store no longer holds dispatchable joins
        ``ctx.dropped_at_confirmation``.
        """
        try:
            outcome = await self._judge_claimed_row(ctx, task_id, snapshot_row)
        except BaseException:
            self._unclaim(task_id)
            raise
        if isinstance(outcome, _ConfirmedClaim):
            return outcome
        self._unclaim(task_id)
        if outcome is _DispatchRefusal.NO_LONGER_DISPATCHABLE:
            ctx.dropped_at_confirmation.add(task_id)
        return outcome

    async def _judge_claimed_row(
        self, ctx: TickContext, task_id: str, snapshot_row: dict,
    ) -> _ConfirmedClaim | _DispatchRefusal:
        """The store's verdict on a claimed winner.  The fresh dependency statuses overlay the tick's status map; every other gate input is the tick's."""
        refreshed = await self._refresh_dispatch_row(snapshot_row)
        if isinstance(refreshed, TaskReadFailed):
            logger.warning(
                'Task %s not dispatched: its row could not be re-read after the claim; '
                'dispatching nothing more this tick: %.300s',
                task_id, refreshed.reason,
            )
            return _DispatchRefusal.UNREADABLE
        if isinstance(refreshed, TaskAbsent):
            logger.info('Task %s not dispatched: the store no longer holds it', task_id)
            return _DispatchRefusal.NO_LONGER_DISPATCHABLE
        fresh = refreshed.task
        passes, signal = False, None
        if ctx.scope.admits(fresh):
            passes, signal = self._passes_dispatch_gates(
                fresh, task_id, {**ctx.status_map, **refreshed.dep_statuses}, ctx.tasks_by_id,
                external_status_cache=ctx.external_cache,
                external_resolver_failed=ctx.external_resolver_failed,
                delivered_check_cache=ctx.delivered_check_cache,
                terminal_dep_records=ctx.terminal_dep_records,
                deferred_terminal_deps=ctx.deferred_terminal_deps,
            )
        if not passes:
            logger.info(
                'Task %s not dispatched: its re-read row no longer passes the dispatch gates '
                '(status=%r, dependencies=%r, dependency statuses=%r)',
                task_id, fresh.get('status'), fresh.get('dependencies'), dict(refreshed.dep_statuses),
            )
            return _DispatchRefusal.NO_LONGER_DISPATCHABLE
        return _ConfirmedClaim(fresh, signal)

    def _note_park_refusal(
        self, ctx: TickContext, task_id: str, modules: list[str], tier: str
    ) -> None:
        """Track *task_id*'s refusal by parks alone, and emit ``park_refused`` when due (task 6328).

        Called at refusal time, before a winner changes the lock table, so the
        blockers are exactly what refused this acquire (INV-5).  A refusal
        outside the class (:func:`orchestrator.park_refusal.is_park_refusal`)
        ends the episode.
        """
        blockers = self.lock_table.blockers(task_id, modules)
        if not is_park_refusal(tier, blockers, self.lock_table.top_park_rank):
            self._park_refusals.end(task_id)
            return
        episode_secs = self._park_refusals.observe(
            task_id,
            now=self._time_source(),
            interval=self.config.park_refused_emit_interval_secs,
        )
        if episode_secs is None or not self.event_store:
            return
        ranks = {
            blocker.owner: self.lock_table.top_park_rank(blocker.owner)
            for blocker in blockers
        }
        self.event_store.emit(
            EventType.park_refused,
            task_id=task_id,
            data={
                'task_id': task_id,
                'priority': tier,
                'episode_secs': episode_secs,
                'blockers': [blocker.as_payload() for blocker in blockers],
                'park_owners': [
                    self._park_owner_entry(ctx, owner, rank)
                    for owner, rank in sorted(ranks.items())
                    if rank is not None
                ],
            },
        )

    def _park_owner_entry(self, ctx: TickContext, owner: str, rank: int) -> dict:
        """One ``park_refused`` park owner: the priority behind its *rank*, its park age, and its own wait.

        ``waiting_on`` is None, meaning unknown, when *owner* is not in this
        tick's task list.  That is a fail-safe, not an expected case:
        ``_phase_park_gc`` runs earlier in the tick and expires the parks of
        every owner missing from it.
        """
        owner_task = ctx.tasks_by_id.get(owner)
        waiting_on = None if owner_task is None else [
            blocker.as_payload()
            for blocker in self.lock_table.blockers(owner, self._get_modules(owner_task))
        ]
        return {
            'owner': owner,
            **rank_payload(rank),
            'park_age_secs': self.lock_table.park_age_secs(owner, now=self._wall_now()),
            'waiting_on': waiting_on,
        }

    async def acquire_next(self, scope: DispatchScope = DispatchScope.ANY) -> TaskAssignment | None:
        """Find next eligible task under the value/h scoring model.

        Pinned tasks dispatch first, then timed gates
        (orchestrator/timed_gates.py), then candidates in
        ``_score_candidates()`` order: tier base is dominant, and age + CPM
        (+ continuity) bonuses order tasks within a tier.

        A *scope* other than ANY restricts this tick's dispatch to the tasks
        the scope admits (the harness passes MAIN_HEALTH_FIX when only the
        reserved run slot is free).

        Returns ``None`` immediately when the scheduler is paused (park-stop).
        The only work while paused is the priority lookup's pin re-read, at
        most once a minute, into a map of its own (not the tick's override
        snapshot); everything else resumes on the first unpaused tick.
        """
        assert self._started, (
            'acquire_next() called before finish_startup() — startup '
            'reconcile sweeps must run before the first dispatch tick '
            '(task 2235)'
        )
        self._last_tick_reserve_hold = None
        if self._paused:
            logger.debug(
                'acquire_next() short-circuit: scheduler is paused (reason=%r)',
                self._pause_reason,
            )
            await self._lookup_pins.refresh_if_due()
            return None

        try:
            await self._apply_warm_base_hard_down_watchdog()
        except Exception:
            logger.warning(
                'Warm-base hard-down watchdog pass raised — continuing tick normally',
                exc_info=True,
            )
        if self._warm_base_hard_down:
            logger.debug(
                'acquire_next() short-circuit: warm-lane base hard-down latch engaged'
            )
            return None

        # Tick clock starts HERE, not at the phase loop: the get_tasks preamble
        # below is a real per-tick cost (an ~11.6MB MCP payload on this repo)
        # and both early returns under it are ticks that happened.  Deliberately
        # after the paused / warm-base-hard-down returns above, which are not
        # dispatch attempts and would otherwise emit every idle_poll_secs for as
        # long as the pause lasts.
        tick_started = time.perf_counter()
        tasks_read_at = self._wall_now()
        tasks = await self.get_tasks(
            statuses=ACTIVE_TASK_STATUSES, distinguish_failure=True,
        )
        if tasks is None:
            # fm read FAILURE (survey finding C3) — do NOT drain.  Draining
            # here would run on an empty TickContext, where the park-hold
            # predicate reads EVERY owner as 'missing', bypassing the D4
            # live-owner guard and force-evicting still-live owners during
            # exactly an fm outage/restart.  Defer instead — the next
            # successful tick will drain any still-queued requests safely.
            self._note_fm_read_failure()
            self._emit_tick_telemetry(None, tick_started, {}, 'get_tasks_failed', None, scope)
            return None
        self._reset_fm_read_failure_streak()
        if not tasks:
            # Genuine EMPTY project (not a failure) — drain queued
            # park-eviction requests even though no active tasks exist. On an
            # empty TickContext the park-hold predicate reads every owner as
            # 'missing' — all queued evictions are processed.  Without this,
            # an operator-enqueued eviction for a stranded park sits in the
            # table indefinitely until some active task happens to appear and
            # trigger a normal tick.
            self._drain_park_eviction_requests(
                TickContext(tasks=[], status_map={}, tasks_by_id={})
            )
            self._emit_tick_telemetry(None, tick_started, {}, 'no_active_tasks', None, scope)
            return None

        index = index_tasks(tasks)

        # Maintain age anchors (resurrected tasks reset their anchor).
        self._journal_age_resets(self.age_anchors.observe(tasks, index.max_id))

        # Per-tick mutable state threaded through the phase methods below
        # (W10-β); the phases fill the index's maps in place.
        ctx = TickContext(
            tasks=tasks,
            status_map=index.status_map,
            tasks_by_id=index.tasks_by_id,
            max_id=index.max_id,
            scope=scope,
            tasks_read_at=tasks_read_at,
        )

        # Ordering-as-data (task 2236, W10-β): drive the whole tick from
        # Scheduler._TICK_PHASE_ORDER — the single source of dispatch
        # order (see the class-level literal for the full ordered list and
        # the tests that assert on it). Per-phase rationale (γ2 dep-status
        # backfill correctness, stale-sweep resurrection-safety, the
        # external-dep-policy exactly-once contract, etc.) now lives on
        # each `_phase_<label>` method's own docstring rather than inline
        # here, since a generic loop has no single call site to hang
        # per-phase commentary off of.
        # Tick telemetry (see EventType.scheduler_tick): the loop below is the
        # orchestrator's throughput constraint and was previously untimed, so a
        # regression to ~14min/tick went unnoticed for months.  try/finally
        # because the common exit is the short-circuit `return` mid-loop, not
        # the fall-through.  `tick_started` was stamped before get_tasks above,
        # so duration_ms covers the whole tick and not just the phases.
        phase_ms: dict[str, int] = {}
        terminal_phase: str | None = None
        assignment: TaskAssignment | None = None
        try:
            for label in self._TICK_PHASE_ORDER:
                phase_started = time.perf_counter()
                try:
                    r = await getattr(self, f'_phase_{label}')(ctx)
                finally:
                    phase_ms[label] = round(
                        (time.perf_counter() - phase_started) * 1000
                    )
                # Explicit check (not a bare `assert`) so the contract is still
                # enforced under `python -O` (asserts stripped) — without it, a
                # phase that forgets to return would fall through to
                # `return r.assignment` on `None` and raise an opaque
                # AttributeError instead of this descriptive error.
                if not (r is _CONTINUE or isinstance(r, TickOutcome)):
                    raise RuntimeError(
                        f'_phase_{label} returned {r!r} — every _phase_* method must '
                        f'return _CONTINUE or a TickOutcome (did it forget a return?)'
                    )
                if r is not _CONTINUE:
                    terminal_phase = label
                    assignment = r.assignment
                    return assignment
            return None
        finally:
            self._settle_reserve_hold(ctx)
            self._emit_tick_telemetry(
                ctx, tick_started, phase_ms, terminal_phase, assignment, scope,
            )

    def _settle_reserve_hold(self, ctx: TickContext) -> None:
        """Keep the tick's reserve holds for :attr:`last_tick_reserve_hold`, and record any as one event.

        A held task a landed consult gated is being driven to done, so it is
        not a hold. Fail-open like the tick telemetry: recording can never
        break dispatch.
        """
        hold = ReserveHoldTick.of(ctx.reserve_holds_not_landed())
        self._last_tick_reserve_hold = hold
        if hold is None or self.event_store is None:
            return
        try:
            self.event_store.emit(EventType.dispatch_reserve_hold, task_id=None, data=hold.event_data())
        except Exception:
            logger.warning('dispatch_reserve_hold emit failed', exc_info=True)

    async def build_task_picture(self) -> TaskPicture | None:
        """What the ordinary pass's read parts see now, built without writing anything.

        The task fetch of :meth:`acquire_next`, then the read parts of its
        writing steps in the pass's order, with the phases' fail-safe values;
        ``None`` when the fetch fails. It touches no age anchor, streak,
        cache, event, snapshot or store (PRD §5.4 "From what: the task
        picture", invariant 12).
        """
        built_at = self._time_source()
        tasks = await self.get_tasks(statuses=ACTIVE_TASK_STATUSES, distinguish_failure=True)
        if tasks is None:
            return None
        index = index_tasks(tasks)
        dep_statuses = await self._read_dep_statuses(tasks, index.status_map)
        status_map = {**index.status_map, **dep_statuses.resolved}
        records = await self._read_terminal_dep_records(tasks, status_map, index.tasks_by_id)
        # Copies, so a consumer's edit never reaches the cross-tick record cache.
        terminal_dep_records = {dep_id: dict(record) for dep_id, record in records.records.items()}
        external = await self._read_external_statuses(tasks)
        delivered = await self._delivered_check_projection(
            tasks, status_map, index.tasks_by_id, terminal_dep_records,
            sweep=self._read_delivered_check_projection,
        )
        overrides = self._overrides_in_force(self._read_overrides(status_map, index.tasks_by_id), status_map)
        priorities = self._read_priorities(tasks, index.tasks_by_id, status_map, overrides)
        return TaskPicture(
            built_at=built_at,
            tasks=tuple(tasks),
            status_map=status_map,
            tasks_by_id=index.tasks_by_id,
            max_id=index.max_id,
            terminal_dep_records=terminal_dep_records,
            deferred_terminal_deps=records.deferred_new,
            external_statuses=dict(external.statuses),
            external_resolver_failed=external.error is not None,
            delivered_check_cache=delivered,
            overrides=MappingProxyType(overrides),
            effective_priorities=MappingProxyType(priorities.effective_priorities),
            transitive_counts=MappingProxyType(priorities.transitive_counts),
        )

    def _emit_tick_telemetry(
        self,
        ctx: TickContext | None,
        tick_started: float,
        phase_ms: dict[str, int],
        terminal_phase: str | None,
        assignment: TaskAssignment | None,
        scope: DispatchScope,
    ) -> None:
        """Emit one ``scheduler_tick`` event summarising the tick just finished.

        Called from ``acquire_next``'s ``finally``, so it also runs for a tick
        that raised, and from the two task-fetch early returns above the phase
        loop — where *ctx* does not exist yet and ``terminal_phase`` carries the
        pseudo-label (``'get_tasks_failed'`` / ``'no_active_tasks'``) naming why
        the tick ended early.  Total-silent on any failure: telemetry must never
        be able to break dispatch, which is the same PROPERTY-1 fail-open rule
        the consult gates follow.
        """
        if self.event_store is None:
            return
        try:
            candidates = ctx.candidates if ctx is not None else None
            self.event_store.emit(
                EventType.scheduler_tick,
                task_id=assignment.task_id if assignment is not None else None,
                data={
                    'duration_ms': round((time.perf_counter() - tick_started) * 1000),
                    'phases': phase_ms,
                    'terminal_phase': terminal_phase,
                    'candidates': len(candidates) if candidates is not None else None,
                    'scope': scope.value,
                },
            )
        except Exception:
            logger.warning('scheduler_tick telemetry emit failed', exc_info=True)

    def task_priority(self, task_id: str) -> TaskPriority:
        """*task_id*'s effective tier, base tier and pin, read from this scheduler's memory.

        The base tier is the one :meth:`get_state_snapshot` exports as
        ``effective_priorities`` (unknown for a task no tick ranked); the pin
        comes from the lookup's own pin map (unknown when no override store is
        wired); the age anchor is the task's first-eligible stamp, also read
        from memory (eligibility_clock.py::EligibilityClock.first_eligible_at).
        A pure dict read: never touches the override store.
        """
        return replace(
            self._lookup_pins.priority(task_id, self._last_effective_priorities.get(task_id)),
            age_anchor=self._eligibility.first_eligible_at(task_id),
        )

    def get_state_snapshot(self) -> SchedulerStateSnapshot:
        """Return a frozen copy of the scheduler's current state.

        Field shapes live in shared/src/shared/scheduler_state.py::SchedulerStateSnapshot.
        ``parks`` reports every active top, pin reservations included;
        ``pin_reservations`` lists the pin-ranked park entries, top or buried.
        """
        pin_queue: list[PinQueueEntry] = []
        if self._override_store:
            try:
                for tid, row in self._override_store.get_pin_queue(self._project_root):
                    pin_queue.append(PinQueueEntry(task_id=tid, order=row.pin_order))
            except Exception:
                if not self._override_store_warned:
                    self._override_store_warned = True
                    logger.warning(
                        'override_store.get_pin_queue failed; pin_queue degraded to empty list',
                        exc_info=True,
                    )

        overrides: dict[str, OverrideRecord] = {}
        if self._override_store:
            try:
                for tid, row in self._override_store.get_overrides(
                    self._project_root
                ).items():
                    overrides[tid] = OverrideRecord(
                        boost_tier=row.boost_tier,
                        pinned=row.pinned,
                        reserve_now=row.reserve_now,
                        ttl_until=row.ttl_until.isoformat() if row.ttl_until else None,
                    )
            except Exception:
                if not self._override_store_warned:
                    self._override_store_warned = True
                    logger.warning(
                        'override_store.get_overrides failed; overrides degraded to empty dict',
                        exc_info=True,
                    )

        held_by_task = self.lock_table.snapshot_held_by_task()
        return SchedulerStateSnapshot(
            skip_counts=dict(self._skip_count),
            parks=_park_records(self.lock_table.snapshot_parks()),
            park_stacks={
                module: tuple(entries)
                for module, entries in self.lock_table.snapshot_park_stacks().items()
            },
            pin_reservations=_park_records(self.lock_table.snapshot_pin_reservations()),
            effective_priorities=dict(self._last_effective_priorities),
            pin_queue=tuple(pin_queue),
            overrides=overrides,
            current_holders=one_holder_per_key(held_by_task),
            held_by_task=held_by_task,
            holder_limits=self.lock_table.snapshot_holder_limits(),
            successor_of=self.lock_table.snapshot_successor_of(),
            lock_depth=self.config.lock_depth,
            is_paused=self.is_paused,
            pause_reason=self.pause_reason,
            pause_class=self.pause_class.value if self.pause_class else None,
            requeue_cooldowns=dict(self._requeue_cooldown_meta),
            snapshot_at=datetime.now(UTC),
        )

    def _build_snapshot_payload(self, state: SchedulerStateSnapshot | None = None) -> str:
        """Serialise the scheduler business state to a stable JSON string for dedup.

        The ``snapshot_at`` stamp is blanked because it changes on every call:
        keeping it would make two snapshots of identical business state
        byte-different, defeating the content-dedup check in
        ``_write_snapshot_best_effort``.  The disk payload keeps the stamp.

        Args:
            state: Pre-fetched snapshot from ``get_state_snapshot()``, so the
                caller that also builds the disk payload takes one snapshot.
                When ``None``, takes the current snapshot.
        """
        if state is None:
            state = self.get_state_snapshot()
        unstamped = state.model_copy(update={'snapshot_at': None})
        return json.dumps(unstamped.to_json(), sort_keys=True)

    def _write_state_snapshot_raw(self, path: Path, payload: str | None = None) -> None:
        """Atomically write the current state snapshot to *path* as JSON.

        Delegates to :func:`shared.safe_io.atomic_write_text` (task 3223),
        which creates parent directories if missing and does the tmp-file +
        ``os.replace`` atomic rename so concurrent readers never see a partial
        write.  ``mode`` is deliberately left at the helper's umask default
        rather than narrowed: this snapshot is read by other processes (the
        dashboard, scripts/drain_check.py).

        Exceptions propagate to the caller (``_write_snapshot_best_effort``),
        which swallows them via its own try/except so the scheduler never stops
        ticking due to a disk issue.  Propagating rather than swallowing here
        ensures bookkeeping (``_last_snapshot_payload``,
        ``_last_snapshot_write_ts``) is only advanced when the write actually
        succeeds — a swallowed failure would silently record a stale snapshot
        as the last-written state, causing subsequent content-identical checks
        to skip a write that never actually persisted.

        Args:
            path: Destination path for the snapshot file.
            payload: Pre-serialised JSON string to write.  When provided
                (the normal path from ``_write_snapshot_best_effort``), avoids
                a redundant ``get_state_snapshot()`` + serialisation call.
                When ``None``, serialises the current state inline (used by
                direct callers such as tests).
        """
        path = Path(path)
        # Serialise the full snapshot (including snapshot_at) for the on-disk
        # record.  Note: this is independent of the dedup payload built in
        # _write_snapshot_best_effort; when a pre-built payload is passed,
        # no second get_state_snapshot() call is needed.
        if payload is None:
            payload = json.dumps(self.get_state_snapshot().to_json())
        safe_io.atomic_write_text(path, payload, encoding='utf-8', mkdir=True)

    def _snapshot_path(self) -> Path | None:
        """The state snapshot's file: the injected path, else under the project root; ``None`` for an unset root."""
        if self._state_snapshot_path is not None:
            return Path(self._state_snapshot_path)
        if not self._project_root or self._project_root == 'None':
            return None
        return scheduler_state_json(self._project_root)

    async def _write_snapshot_best_effort(self, force: bool = False) -> None:
        """Write the scheduler state snapshot to the default path off the event loop.

        Derives the path from ``_project_root`` and offloads the JSON
        serialise + atomic-rename to a thread via ``asyncio.to_thread`` so
        the event loop is not blocked during disk I/O.

        At the expected tick rate (~1 tick/s per agent, bursting to ~20/s
        during pin-queue drains) and typical snapshot sizes (< 1 MB for
        1 500 tasks), each write costs a few ms of disk I/O that is now
        transparent to the event loop.

        **Throttle (time gate)**: writes are coalesced to at most one per
        ``config.snapshot_min_write_interval_secs`` (default 250 ms).  The
        first-ever write always proceeds.  Throttled ticks are O(1) *when
        ``self._snapshot_write_lock`` is uncontended*: ``asyncio.Lock.acquire``
        does not yield when the lock is free, so the fast path is a single
        monotonic subtraction with no JSON serialisation.  Under contention
        (e.g. a throttled tick arriving while a concurrent flush holds the
        lock), the tick must first acquire the lock and may briefly wait
        behind the in-flight write before the throttle check coalesces it;
        see the latency-tradeoff comment immediately above
        ``async with self._snapshot_write_lock:`` below.  Pass
        ``force=True`` to bypass the throttle and guarantee an immediate
        write (used by ``flush_state_snapshot``).

        **Content dedup**: after the time gate passes, ``get_state_snapshot()``
        is called once and the dedup payload (without ``snapshot_at``) is built
        via ``_build_snapshot_payload(state)``.  If byte-identical to
        ``_last_snapshot_payload``, the disk write is skipped but
        ``_last_snapshot_write_ts`` is still updated to prevent
        re-serialisation on every tick of an unchanged steady state.  The full
        disk payload (with ``snapshot_at``) is only serialised when a write is
        actually needed, avoiding redundant work on dedup hits.
        ``force=True`` always writes regardless of content equality.

        Bookkeeping (``_last_snapshot_payload``, ``_last_snapshot_write_ts``)
        is advanced only after a confirmed successful write: exceptions from
        ``_write_state_snapshot_raw`` propagate to the outer try/except, which logs
        a warning and returns without touching bookkeeping — preventing a
        failed write from being recorded as the last-written state.

        Swallows all exceptions so the scheduler never stops ticking due to
        disk or serialisation errors.
        """
        # Guard: defensive belt-and-suspenders against a _project_root that
        # bypassed pydantic validation.  Under normal operation this branch is
        # unreachable: config.py:875 types project_root as
        #   Path = Field(default=Path('.'))
        # with an after-validator at config.py:880-883 that calls .resolve(),
        # and validate_assignment=True at config.py:948 — so pydantic rejects
        # None on both construction and assignment.  The only path that produces
        # 'None'/empty in _project_root (set at scheduler.py:692 via
        # str(config.project_root)) is a value that bypassed pydantic
        # validation entirely, e.g. via object.__setattr__ as the task-1334
        # guard tests do.  Without this check, Path('None') / 'data' /
        # 'orchestrator' / 'scheduler_state.json' would create a directory
        # literally named ./None/ under the process CWD.  Refuse the write
        # instead.  This guard MUST run before any timestamp bookkeeping so a
        # no-project-root scheduler does not advance _last_snapshot_write_ts
        # for a write that never happens.
        #
        # Skipped entirely when ``self._state_snapshot_path`` is set (task
        # 2418): an explicit injected path is always honored regardless of
        # ``_project_root``, which some callers must independently set to a
        # non-writable value for use as an OverrideStore lookup key.
        path = self._snapshot_path()
        if path is None:
            if not self._snapshot_guard_warned:
                self._snapshot_guard_warned = True
                logger.warning(
                    'scheduler state snapshot skipped: project_root unset/invalid (%r)',
                    self._project_root,
                )
            return
        # Lock serialises the time-gate read → await → bookkeeping write section
        # so concurrent tick/flush callers never race on the stale timestamp or
        # on the shared .json.tmp path.  The project-root guard above stays
        # outside: it is O(1), touches no shared state, and acquiring the lock
        # for a guaranteed no-op would needlessly block no-project-root callers.
        # Latency tradeoff: a tick's snapshot attempt may briefly wait here
        # behind an in-flight flush's disk write; that serialisation is the
        # deliberate cost of preventing concurrent .json.tmp corruption.
        async with self._snapshot_write_lock:
            # Leading-edge time throttle.  Coalesces ticks within the configured
            # minimum interval at O(1) cost (monotonic subtraction only).
            # force=True bypasses the gate to guarantee a fresh write (e.g. flush
            # on quiescence/shutdown).
            now = self._time_source()
            if not force:
                interval = self.config.snapshot_min_write_interval_secs
                if (
                    self._last_snapshot_write_ts is not None
                    and (now - self._last_snapshot_write_ts) < interval
                ):
                    return  # throttled: within the coalesce window, no I/O
            # Time gate passed (or force=True): build the payload once.
            # Note: payload is built ONLY after the gate passes so throttled ticks
            # remain O(1) — they never reach this serialisation point.
            try:
                # Compute the state dict once; _build_snapshot_payload uses it for
                # the dedup comparison and disk_payload carries it to disk — no
                # second get_state_snapshot() call on the write path.
                state = self.get_state_snapshot()
                payload = self._build_snapshot_payload(state)
                # Content dedup: skip the disk write if the business state has not
                # changed since the last write.  Still advance the timestamp so the
                # next throttle window starts from now (prevents re-serialisation
                # every tick during an unchanged steady state).
                # force=True always writes, regardless of content equality.
                if not force and payload == self._last_snapshot_payload:
                    self._last_snapshot_write_ts = now
                    return
                # Build the disk payload (full state including snapshot_at) only
                # after the dedup check — avoids serialising when a dedup skip
                # applies.  Passed directly to _write_state_snapshot_raw to avoid a
                # second get_state_snapshot() call on the actual write path.
                disk_payload = json.dumps(state.to_json())
                await asyncio.to_thread(self._write_state_snapshot_raw, path, disk_payload)
                # Bookkeeping advanced only after a confirmed successful write.
                # _write_state_snapshot_raw propagates exceptions so these lines are
                # unreachable when the disk write fails — preventing a stale
                # snapshot from being recorded as last-written.
                self._last_snapshot_payload = payload
                self._last_snapshot_write_ts = now
            except Exception:
                logger.warning('_write_snapshot_best_effort failed', exc_info=True)

    async def flush_state_snapshot(self) -> None:
        """Force an immediate state snapshot write, bypassing the throttle.

        Guarantees that the on-disk snapshot reflects the most recent in-memory
        state regardless of how recently the last throttled write occurred.
        Intended for shutdown or quiescence paths where a stale-on-disk read
        would be incorrect.

        The project_root guard still applies: if ``_project_root`` is unset,
        this is a no-op (there is nowhere to write, even under force).
        """
        await self._write_snapshot_best_effort(force=True)

    async def _persist_files_metadata(self, task_id: str, files: list[str]) -> bool:
        """Persist file-level paths as ``metadata['files']`` via a
        Stage-2-preserving read-modify-write.

        Sibling keys attached by Stage-2 reconciliation (``memory_hints``,
        ``_causation_id``) survive because the merge policy is
        ``{**fresh_md, 'files': honest}`` — existing keys win except ``files``.

        ``files`` must be file-level paths (not depth-coarsened module paths).
        Directory entries are stripped via ``sanitize_files_for_persist`` so that the
        persisted ``metadata.files`` field always holds genuine file paths —
        making it genuinely idempotent at all lock depths.  On restart
        ``_get_modules`` can re-derive the correct module lock from a file-level
        path; a coarsened directory path would be stripped by the α strip,
        yield no derived modules, and fall back to ``task-<id>`` (under-locking).

        Returns ``True`` when ``update_task`` reports success, ``False``
        otherwise.  Logs a warning on failure but never raises — callers that
        have already applied the in-memory narrowing should continue even when
        the durable write fails (reconcile/next-plan will retry).
        """
        fresh = await self.get_task(task_id)
        fresh_md = (fresh.get('metadata') or {}) if isinstance(fresh, dict) else {}
        honest = sanitize_files_for_persist(files)
        dropped = sorted(set(files) - set(honest))
        if dropped:
            logger.debug(
                'Task %s: _persist_files_metadata stripped %d directory-shaped entr%s '
                '(%s); these entries have no file-level representation in metadata.files '
                'and cannot be re-derived from it at restart — lock narrowing on '
                'restart is possible for directory-only plan entries.',
                task_id,
                len(dropped),
                'ies' if len(dropped) > 1 else 'y',
                dropped,
            )
        merged = {**fresh_md, 'files': honest}
        updated = bool(await self.update_task(task_id, merged))
        if not updated:
            logger.warning(
                'Task %s: metadata.files persist failed (non-critical — '
                'in-memory state already applied; reconcile/next-plan will retry).',
                task_id,
            )
        return updated

    async def acquire_uncontested(
        self, task_id: str, modules: list[str], *, reason: str,
    ) -> UncontestedAcquisition:
        """The live-slot widen: take every free key of *modules*, name the rest.

        For a task whose workflow is running. Unlike
        :meth:`handle_blast_radius_expansion`, which re-pends the row and
        releases every lock on a conflict and so must never be used mid-EXECUTE
        (task 3090 ruling), this never re-pends, never releases and never
        writes status. A contested key comes back as a Blocker naming its
        holder. Acquired keys emit ``lock_acquired`` with *reason* through the
        single lock-event writer and refresh the module cache through its
        single writer.
        """
        result = self.lock_table.acquire_uncontested(task_id, modules)
        if result.acquired:
            self._emit_lock_event(
                EventType.lock_acquired,
                task_id=task_id,
                modules=list(result.acquired),
                reason=reason,
            )
            self._write_module_cache(
                task_id, sorted(self.lock_table.held_modules(task_id))
            )
        return result

    def restore_hold(
        self, task_id: str, modules: list[str], *, reason: str,
    ) -> UncontestedAcquisition:
        """Re-take, for a task no workflow runs, every free key of *modules*; name the rest.

        Unlike :meth:`acquire_uncontested` it writes no module cache (a partial
        set cached there would under-lock a later dispatch), status or park.
        Synchronous, so a caller's check and this acquire cannot interleave.
        The hold stays restored until a release of the task or a dispatch of
        it ends that for good (:meth:`holds_restored`). The caller is
        ``orchestrator/src/orchestrator/recovered_merge_holds.py::RecoveredMergeHolds``.
        """
        result = self.lock_table.acquire_uncontested(task_id, modules)
        if result.acquired:
            self._restored_holds.add(task_id)
            self._emit_lock_event(
                EventType.lock_acquired,
                task_id=task_id,
                modules=list(result.acquired),
                reason=reason,
            )
        return result

    def holds_restored(self, tid: str) -> bool:
        """True while *tid*'s locks are the hold :meth:`restore_hold` took; a dispatch ends it for good."""
        return tid in self._restored_holds

    def release_restored_hold(self, task_id: str) -> bool:
        """End *task_id*'s restored hold through :meth:`release`; False, releasing nothing, once superseded."""
        if task_id not in self._restored_holds:
            return False
        self.release(task_id)
        return True

    def acquire_as_successor(
        self, task_id: str, modules: list[str], *, predecessor: str, priority: str,
    ) -> bool:
        """Take *modules* for *task_id* as the successor of *predecessor*; False when refused.

        The lock half of the early-start claim
        (``plans/early-start-on-predecessor-branch-prd.md`` section 5.4, step
        c): :meth:`ModuleLockTable.try_acquire_as_successor` declares the
        relation and takes the keys in one step, and the acquire emits
        ``lock_acquired`` (with ``successor_of``) through the single
        lock-event writer.  Synchronous, so it fits the claim's uninterrupted
        step.  It neither marks the task dispatched nor writes the snapshot;
        the claim does both around it.
        """
        if not self.lock_table.try_acquire_as_successor(
            task_id, modules, predecessor=predecessor,
        ):
            return False
        self._emit_lock_event(
            EventType.lock_acquired,
            task_id=task_id,
            modules=sorted(self.lock_table.held_modules(task_id)),
            priority=priority,
        )
        return True

    def early_start_shortlist(
        self, picture: TaskPicture, waiting_predecessors: Collection[str],
    ) -> EarlyStartShortlist:
        """Step (a) of the early-start selection: the dependents that qualify on a waiting predecessor.

        ``plans/early-start-on-predecessor-branch-prd.md`` section 5.4 (a).
        Judged on the picture and the live lock table; writes nothing.
        """
        return self._early_start_candidates(picture, {}, waiting_predecessors)

    def _early_start_candidates(
        self,
        picture: TaskPicture,
        statuses: Mapping[str, str],
        waiting_predecessors: Collection[str],
        rows: Mapping[str, dict] | None = None,
    ) -> EarlyStartShortlist:
        """Every pending dependent still waiting on a waiting predecessor, as a candidate in rank order or a refusal.

        *statuses* overlay the picture's status map.  A task is judged on its
        row in *rows* when it has one, else on the picture's row with its
        overlaid status.  A dependent whose dependencies the overlay reports
        all satisfied (its predecessor finished since the picture) waits on
        nothing, so it is neither.  Synchronous, and writes nothing.
        """
        status_map = {**picture.status_map, **statuses}
        candidates: list[EarlyStartCandidate] = []
        refusals: list[EarlyStartRefusal] = []
        for predecessor in sorted(waiting_predecessors, key=id_tie_break):
            for picture_row in picture.tasks:
                tid = str(picture_row.get('id', ''))
                if status_map.get(tid) != 'pending':
                    continue
                row = judged_row(picture_row, status_map, rows or {})
                if predecessor not in dependency_ids(row):
                    continue
                verdict = picture_deps_verdict(
                    row, picture, status_map, waiting_predecessors=frozenset({predecessor}),
                )
                if verdict.satisfied:
                    continue
                reason = self._early_start_qualification_refusal(
                    row, tid, predecessor, verdict, picture, status_map,
                )
                if reason is not None:
                    refusals.append(EarlyStartRefusal(reason, dependent=tid, predecessor=predecessor))
                    continue
                candidates.append(EarlyStartCandidate(
                    dependent=tid,
                    predecessor=predecessor,
                    task=row,
                    keys=tuple(self._peek_modules(row)),
                    priority=picture.priority_of(tid),
                ))
        candidates.sort(key=lambda candidate: candidate.rank_key)
        return EarlyStartShortlist(candidates=tuple(candidates), refusals=tuple(refusals))

    async def select_early_start(
        self,
        picture: TaskPicture,
        reads: StepReads,
        waiting_predecessors: Collection[str],
        holds: EarlyStartHolds,
    ) -> EarlyStartSelection:
        """Step (c) of the early-start selection: claim the first qualifying pair, then its bookkeeping.

        ``plans/early-start-on-predecessor-branch-prd.md`` section 5.4 (c).
        The claim is one synchronous step (invariant 11); only a claim is
        followed by the ordinary start's bookkeeping.  The lock event was
        emitted by the acquire, and the store row was re-read in step (b).
        A claim whose bookkeeping raises or is cancelled is released before
        the exception propagates, since its caller never receives it.
        """
        selection = self._select_and_claim_early_start(picture, reads, waiting_predecessors, holds)
        claim = selection.claim
        if claim is None:
            return selection
        try:
            await self._settle_dispatch(
                claim.dependent, list(claim.keys),
                tier=claim.tier, signal=self._dispatch_cooldown_signal(claim.task),
            )
            await self._write_snapshot_best_effort()
        except BaseException:
            self.release_early_start_claim(claim)
            raise
        return selection

    def _select_and_claim_early_start(
        self,
        picture: TaskPicture,
        reads: StepReads,
        waiting_predecessors: Collection[str],
        holds: EarlyStartHolds,
    ) -> EarlyStartSelection:
        """Re-derive the candidates against the live lock table and the reads, and claim the first that passes.

        Synchronous: nothing can start a task between the checks and the claim.
        The system holds are read before any candidate (invariant 13).  Each
        read dependent is judged on its store row against fresh dependency
        statuses; a candidate step (b) did not read is skipped.  The tier
        condition is weighed before the acquire, so a refused pair takes no key.
        """
        held = self._early_start_hold_reasons(holds)
        if held:
            return EarlyStartSelection(
                claim=None, refusals=tuple(EarlyStartRefusal(reason) for reason in held),
            )
        statuses = dict(reads.statuses)
        for pair in reads.pairs.values():
            statuses.update(pair.dependent_row.dep_statuses)
        rows = {dependent: pair.dependent_row.task for dependent, pair in reads.pairs.items()}
        shortlist = self._early_start_candidates(picture, statuses, waiting_predecessors, rows)
        competitors = self._early_start_competitors(picture, statuses, rows)
        refusals = list(shortlist.refusals)
        for index, candidate in enumerate(shortlist.candidates):
            dependent, predecessor = candidate.dependent, candidate.predecessor
            pair = reads.pairs.get(dependent)
            if pair is None or pair.predecessor != predecessor or not self.lock_table.is_held(predecessor):
                continue
            refusal = self._early_start_reads_refusal(candidate, pair, picture, statuses, competitors)
            if refusal is not None:
                refusals.append(refusal)
                continue
            keys = list(candidate.keys)
            tier = candidate.priority.base_tier or coerce_tier(candidate.task.get('priority'))
            if not self.acquire_as_successor(dependent, keys, predecessor=predecessor, priority=tier):
                reason = (
                    EarlyStartRefusalReason.KEY_RESERVED
                    if self.lock_table.park_owners_blocking(dependent, keys)
                    else EarlyStartRefusalReason.KEY_UNAVAILABLE
                )
                refusals.append(EarlyStartRefusal(reason, dependent=dependent, predecessor=predecessor))
                continue
            self._dispatched.add(dependent)
            self._restored_holds.discard(dependent)
            refusals.extend(
                EarlyStartRefusal(
                    EarlyStartRefusalReason.PREDECESSOR_HAS_DEPENDENT,
                    dependent=other.dependent, predecessor=predecessor,
                )
                for other in shortlist.candidates[index + 1:]
                if other.predecessor == predecessor
            )
            claim = EarlyStartClaim(
                dependent=dependent,
                predecessor=predecessor,
                keys=candidate.keys,
                stacked_commit=pair.predecessor_tip,
                tier=tier,
                task=pair.dependent_row.task,
            )
            self._early_start_claims[dependent] = claim
            return EarlyStartSelection(claim=claim, refusals=tuple(refusals))
        return EarlyStartSelection(claim=None, refusals=tuple(refusals))

    def _early_start_competitors(
        self, picture: TaskPicture, statuses: Mapping[str, str], rows: Mapping[str, dict],
    ) -> tuple[Competitor, ...]:
        """The tasks the tier condition weighs: pending in the overlaid statuses and not started."""
        status_map = {**picture.status_map, **statuses}
        competitors: list[Competitor] = []
        for picture_row in picture.tasks:
            tid = str(picture_row.get('id', ''))
            if status_map.get(tid) != 'pending' or tid in self._dispatched:
                continue
            row = judged_row(picture_row, status_map, rows)
            competitors.append(Competitor(
                task_id=tid, task=row, keys=tuple(self._peek_modules(row)),
                priority=picture.priority_of(tid),
            ))
        return tuple(competitors)

    def _early_start_reads_refusal(
        self,
        candidate: EarlyStartCandidate,
        pair: PairReads,
        picture: TaskPicture,
        statuses: Mapping[str, str],
        competitors: tuple[Competitor, ...],
    ) -> EarlyStartRefusal | None:
        """Step (c)'s check of a qualified candidate: why step (b)'s reads, the started set or a higher tier refuse it; None when it may be claimed."""
        dependent, predecessor = candidate.dependent, candidate.predecessor
        reason = check_refusal(pair.predecessor_checks)
        if reason is None and not branch_admits(pair.dependent_row.task, predecessor, pair.dependent_branch):
            reason = EarlyStartRefusalReason.HAS_BRANCH
        if reason is None and (dependent in self._dispatched or self.lock_table.is_held(dependent)):
            reason = EarlyStartRefusalReason.NOT_ELIGIBLE
        if reason is not None:
            return EarlyStartRefusal(reason, dependent=dependent, predecessor=predecessor)
        blocking = higher_tier_blocker(
            candidate, competitors, picture=picture, statuses=statuses, lock_table=self.lock_table,
        )
        if blocking is None:
            return None
        return EarlyStartRefusal(
            EarlyStartRefusalReason.HIGHER_TIER_WAITING,
            dependent=dependent, predecessor=predecessor, blocking_task=blocking,
        )

    def _early_start_hold_reasons(self, holds: EarlyStartHolds) -> list[EarlyStartRefusalReason]:
        """Every system hold on early starts: the scheduler's own, then the harness's in *holds*.

        Reads only: the host-load gate is read without its degradation warning
        and touches no state (invariant 12).
        """
        reasons: list[EarlyStartRefusalReason] = []
        if not self.config.early_start.enabled:
            reasons.append(EarlyStartRefusalReason.DISABLED)
        if self.config.psi_admission.enabled and self._psi_hold(self._read_psi_sample()) is not None:
            reasons.append(EarlyStartRefusalReason.HOST_LOAD)
        if self._paused:
            reasons.append(EarlyStartRefusalReason.SCHEDULER_PAUSED)
        if self._warm_base_hard_down:
            reasons.append(EarlyStartRefusalReason.WARM_BASE_DOWN)
        return reasons + holds.reasons()

    def release_early_start_claim(self, claim: EarlyStartClaim) -> bool:
        """The release path for a claim whose launch fails (PRD section 5.4 (d)).

        False when *claim* is not the scheduler's live claim for its
        dependent: never made, already released, or superseded by a later
        claim or an ordinary release.  A claim whose predecessor has since
        released is still live, and is released.

        Goes through :meth:`release`, which drops the keys, any relation still
        in force and the started mark, emits ``lock_released`` and arms no
        cooldown: :meth:`_unclaim` is for a hold no ``lock_acquired``
        announced, and leaves a successor relation in force.
        """
        if (
            self._early_start_claims.get(claim.dependent) is not claim
            or claim.dependent not in self._dispatched
        ):
            return False
        self.release(claim.dependent)
        return True

    def _early_start_qualification_refusal(
        self,
        row: dict,
        tid: str,
        predecessor: str,
        verdict: DepsVerdict,
        picture: TaskPicture,
        status_map: dict[str, str],
    ) -> EarlyStartRefusalReason | None:
        """Step (a)'s qualification: why *row* may not start early on *predecessor*'s branch, in the PRD's check order; None when it may.

        *verdict* is *row*'s dependency verdict with *predecessor* set aside.
        """
        if self.lock_table.successor_relation(predecessor) is not None:
            return EarlyStartRefusalReason.PREDECESSOR_HAS_DEPENDENT
        if self.is_deterministic(row):
            return EarlyStartRefusalReason.NOT_CODE_TASK
        if (row.get('metadata') or {}).get('milestone'):
            return EarlyStartRefusalReason.HAS_MILESTONE
        if verdict.waiting_predecessor != predecessor:
            return EarlyStartRefusalReason.NOT_ONLY_DEPENDENCY
        eligible, _signal = self._eligible_for_dispatch(
            row, tid, status_map, **picture.dependency_inputs(), set_aside=predecessor,
        )
        if not eligible:
            return EarlyStartRefusalReason.NOT_ELIGIBLE
        return None

    async def handle_blast_radius_expansion(
        self,
        task_id: str,
        current: list[str],
        needed: list[str],
        *,
        persist_files: list[str] | None = None,
    ) -> BlastRadiusResult:
        """Handle plan refining blast radius (widening, narrowing, or shift).

        1. Try acquire any additional locks (needed − current)
        2. On success, release any stale locks (current − needed) so other
           tasks can acquire modules the refined plan no longer touches
        3. On acquire failure: update task with new modules, reset to pending,
           release current locks.  Returns ``BlastRadiusResult(applied=False)``,
           carrying ``repend_error`` when the pending write died (locks then
           stay held); steps 1-2 and the no-op return ``applied=True``.

        ``persist_files`` — optional list of raw file-level paths to store in
        ``metadata.files`` when the persist branch fires.  If supplied, these
        are written instead of ``needed`` (which is depth-coarsened and
        therefore directory-shaped at depth<5).  When ``None`` the call falls
        back to ``needed``; because ``needed`` is depth-coarsened and therefore
        directory-shaped, ``_persist_files_metadata`` will strip those entries
        to an empty list — effectively writing ``metadata.files = []``
        (defer-to-architect), **not** the module paths.  All production call
        sites supply ``persist_files`` explicitly; the ``None`` default exists
        for callers that pass file-level ``needed`` (where strip is a no-op).
        Use ``persist_files if persist_files is not None else needed`` (identity
        check, not truthiness) so an explicit empty list persists ``[]`` rather
        than silently falling back to ``needed``.
        """
        depth = self.config.lock_depth
        current_set = {normalize_lock(m, depth) for m in current}
        needed_set = {normalize_lock(m, depth) for m in needed}
        additional = sorted(needed_set - current_set)
        stale = sorted(current_set - needed_set)
        if not additional and not stale:
            return BlastRadiusResult(applied=True)

        # Determine what to write to metadata.files.  When the caller supplies
        # raw file-level paths via persist_files, use those; otherwise fall back
        # to needed (depth-coarsened).  NOTE: because needed is directory-shaped
        # at depth<5, _persist_files_metadata will strip it to [] — the None
        # fallback effectively writes metadata.files=[] (defer-to-architect) for
        # any caller that passes only coarsened module paths.  All production
        # call sites (workflow.py) pass persist_files explicitly to avoid this.
        # The `is not None` guard (not truthiness) is intentional: an explicit []
        # means "no files declared / defer-to-architect" and must persist as [],
        # not silently fall back to needed.
        files_to_persist = persist_files if persist_files is not None else needed

        released: list[str] = []
        if not additional or self.lock_table.try_acquire_additional(task_id, additional):
            if additional:
                # A WIDEN/SHIFT really does take new module locks here, so it
                # emits a lock_acquired for them like any other acquire.  Without
                # this the predictor never sees a start for the widened modules:
                # the eventual full release names them (they are in
                # lock_table._held), the history has no matching open span, and
                # they are discarded as orphan releases — so refinement-acquired
                # holds contribute nothing, forever.  Worse for a pure SHIFT,
                # where every original module is stale and every new one is
                # additional: the task's open-span set empties out and
                # predicted_remaining refuses for a task that is demonstrably
                # holding locks right now — the exact case task η must reason
                # about.  Routed through _emit_lock_event so the durable stream
                # gains the row too: feeding only the in-process history would
                # make the live feed and seed_from_event_store disagree about
                # this hold, which is the drift INV-5 forbids.
                self._emit_lock_event(
                    EventType.lock_acquired,
                    task_id=task_id,
                    modules=additional,
                    reason='plan_refinement',
                )
            if stale:
                released = self.lock_table.release_subset(task_id, stale)
                if released:
                    self._emit_lock_event(
                        EventType.lock_released,
                        task_id=task_id,
                        modules=released,
                        reason='plan_refinement',
                    )
            # Persist metadata.files on EVERY successful refinement (widen,
            # narrow, or shift) — hoisted OUT of `if stale:` so a pure widen
            # persists too (task 2868).  A pure widen advances the lock table
            # (try_acquire_additional above), plan.files (caller side), and
            # _module_cache (below) to the widened set; without this persist it
            # would leave metadata.files a durable strict-subset, and on restart
            # the scheduler would re-derive self.modules from the under-declared
            # metadata.files and re-dispatch under-locked.  Persisting here — not
            # just when stale locks are released — closes that window so a pure
            # widen cannot leave metadata.files under-declared.  Mirrors commit
            # 4e6e501cc5's _write_module_cache hoist (below).  Best-effort:
            # in-memory refinement already applied; return True even on update
            # failure.  Shares the same read-modify-write logic as the requeue
            # branch (see _persist_files_metadata below).
            updated = await self._persist_files_metadata(task_id, files_to_persist)
            # Emit set_to_plan to signal the DURABLE persist (lock_released
            # above signals the in-memory release; this signals durability).
            # persisted=False lets the reify ζ gate distinguish a failed
            # write from a successful one without a separate metadata read.
            # Hoisted alongside the persist so a pure widen (released=[],
            # acquired=additional) emits the durability signal too — persisting
            # without emitting would starve the ζ gate of widen-persist telemetry.
            # The event payload carries `needed` (lock-level) — not the
            # file-level persist set — to preserve the reify ζ-gate contract
            # and existing event tests (set_to_plan.files == needed).
            if self.event_store:
                self.event_store.emit(
                    EventType.set_to_plan,
                    task_id=task_id,
                    data={
                        'files': needed,
                        'released': released,
                        'acquired': additional,
                        'persisted': bool(updated),
                    },
                )
            # Keep _module_cache in sync with the lock table on every
            # successful refinement (widen, narrow, or shift) — not just the
            # acquire-FAILURE branch below.  Without this, a successful
            # NARROW (release_subset above frees `stale`) left a stale, wider
            # cache entry in place; because _get_modules is cache-first, a
            # later read could return modules this task no longer holds
            # (the δ over-claim class) until the terminal/redispatch
            # eviction sweep happened to clear the entry. Routes through the
            # single-writer seam so cached and held module sets cannot
            # diverge.
            self._write_module_cache(task_id, sorted(needed_set))
            logger.info(f'Task {task_id} expanded to modules: {needed}')
            return BlastRadiusResult(applied=True)

        # Can't acquire — reset task
        logger.warning(
            f'Task {task_id} needs modules {needed} but locks unavailable. Requeuing.'
        )
        # Cache expanded modules in memory so _get_modules uses them on retry
        self._write_module_cache(task_id, sorted(needed_set))
        # Read-modify-write so memory_hints / _causation_id attached by Stage-2
        # reconciliation survive the blast-radius-failure files write (task 1511).
        # get_task already swallows MCP errors → None, so the isinstance guard
        # degrades gracefully to the prior {'files': files_to_persist} write
        # (see _persist_files_metadata).  This is intentionally backend-only —
        # the scheduler holds no per-task in-memory metadata to merge with.
        # Merge policy: {**fresh_md, 'files': honest} — Stage-2 sibling keys survive.
        await self._persist_files_metadata(task_id, files_to_persist)
        try:
            await self.set_task_status(task_id, 'pending')
        except RuntimeError as e:
            # Transient retries exhausted — keep locks held so the worktree
            # stays reserved for this task; the next reconcile cycle (mid-run
            # sweep or startup) will revert the in-progress status when the
            # backend recovers.  Releasing locks here would let another task
            # claim the modules while this one is still nominally in-progress.
            # The error is returned so the workflow's run()-exit contract
            # records the exit as store-unavailable
            # (orchestrator/src/orchestrator/exit_contract.py).
            logger.warning(
                'Task %s: set_task_status(pending) failed during '
                'blast-radius requeue (%s) — keeping locks held for '
                'reconcile to recover.', task_id, e,
            )
            return BlastRadiusResult(applied=False, repend_error=e)
        # Route through Scheduler.release (requeued=True — status was just set
        # to 'pending'): the single writer that emits lock_released, clears the
        # dispatch guard and arms the anti-hot-loop cooldown.  Stays AFTER that
        # status write (INV-6).  Why a bare lock_table.release here was a
        # stuck-lock hazard: contract C5 / task 3818, written up in
        # orchestrator/tests/test_lock_release_single_writer_guard.py.
        self.release(task_id, requeued=True)
        return BlastRadiusResult(applied=False)

    def _arm_requeue_cooldown(self, task_id: str, armed_n: int | None) -> None:
        """Write *task_id*'s re-dispatch cooldown deadline and snapshot meta.

        Extracted from :meth:`release` (task 3317 amend) for ONE reason: this
        is the only fallible work in that method, and it runs BEFORE
        ``lock_table.release``.  The pre-3317 arming was a single float add
        that could not raise; it is now an exponential shift, an injectable
        rng call, a wall-clock read and a ``timedelta`` construction.  An
        exception escaping any of those would skip the lock-table release,
        the reservation cleanup, ``_hold_history.forget`` and
        ``_settle_backfill_grant`` — stranding the task's module locks with
        no owner left to free them.  That is exactly the stuck-lock hazard
        contract C5 / task 3818 exists to prevent
        (``test_lock_release_single_writer_guard.py``), so this method is
        TOTAL: it always arms something and never propagates.

        *armed_n* is the consumed ``_pending_transient_cooldown`` stamp —
        ``None`` for a genuine / unstamped requeue (flat cooldown), else the
        post-increment transient count driving the jittered exponential.

        On an unexpected failure it logs at ERROR with the full traceback and
        the inputs, then falls back to the pre-3317 flat
        ``requeue_cooldown_secs``.  That is a fail-soft, but a LOUD one, and
        the alternative it replaces is a wedged module lock: a
        too-short cooldown is recoverable on the next tick, a lock nobody
        holds is not.  The fallback touches only a float add and an attribute
        read — the same two operations the rest of the scheduler already
        depends on — so it cannot itself raise where the caller could not.
        """
        try:
            if armed_n is None:
                cooldown = envelope = self.config.requeue_cooldown_secs
            else:
                cooldown, envelope = transient_requeue_cooldown(
                    armed_n,
                    base_secs=self.config.transient_requeue_backoff_base_secs,
                    cap_secs=self.config.transient_requeue_backoff_cap_secs,
                    rng=self._jitter_source,
                )
            # One wall-clock read, so expires_at - armed_at is exactly armed_secs.
            armed_at = self._wall_now()
            meta = RequeueCooldown(
                armed_secs=round(cooldown, 3),
                envelope_secs=round(envelope, 3),
                transient=armed_n is not None,
                transient_count=armed_n or 0,
                armed_at=armed_at.isoformat(),
                expires_at=(armed_at + timedelta(seconds=cooldown)).isoformat(),
            )
        except Exception:
            logger.exception(
                'Task %s: transient requeue cooldown arming failed '
                '(n=%r, base=%r, cap=%r) — falling back to the flat %.1fs '
                'cooldown so the module locks below still release. '
                'Check transient_requeue_backoff_{base,cap}_secs and '
                'transient_requeue_cap.',
                task_id,
                armed_n,
                self.config.transient_requeue_backoff_base_secs,
                self.config.transient_requeue_backoff_cap_secs,
                self.config.requeue_cooldown_secs,
            )
            cooldown = self.config.requeue_cooldown_secs
            meta = None
        self._requeue_until[task_id] = self._time_source() + cooldown
        if meta is None:
            # Drop rather than publish a half-built entry: `requeue_cooldowns`
            # promises a fixed six-field JSON-native shape, and a partial one
            # would be worse to read than an absent one.  The deadline above
            # still gates re-dispatch, and `_gc_expired_cooldowns` tolerates a
            # deadline with no meta behind it.
            self._requeue_cooldown_meta.pop(task_id, None)
        else:
            self._requeue_cooldown_meta[task_id] = meta

    def release(self, task_id: str, *, requeued: bool = False) -> None:
        """Release all module locks for a task and clear dispatch guard.

        When *requeued*, this also arms the anti-hot-loop cooldown that gates
        re-dispatch — and as of task 3317 (PRD contract C3) it arms ONE OF TWO
        cooldowns, discriminated by the ``_pending_transient_cooldown`` stamp
        ``record_requeue``'s transient route left behind:

        - NO stamp — a GENUINE requeue, or an arming with no preceding
          ``record_requeue`` at all (the blast-radius requeue above, and
          ``arm_requeue_cooldown``).  Arms the FLAT
          ``config.requeue_cooldown_secs``, exactly as before.
        - A stamp — a TRANSIENT (server-side 5xx) requeue.  Arms
          ``transient_requeue_cooldown(n)``: a jittered exponential drawn from
          ``[envelope/2, envelope]`` where
          ``envelope = min(config.transient_requeue_backoff_base_secs *
          2**(n-1), config.transient_requeue_backoff_cap_secs)`` and ``n`` is
          the stamped post-increment transient count.  A sustained provider
          outage therefore backs a task off 30 → 60 → 120 → 240 → 480 → 900s
          instead of retrying flat every 30s.

        Both knobs are read from ``self.config`` HERE, at arm time, which is
        what makes them green-tier hot-reloadable with no reload hook (see
        ``RELOADABLE_FIELDS``); an already-armed deadline keeps its old window.

        ``_requeue_until``'s value type is unchanged — a monotonic deadline
        float — because the eligibility readers, the per-tick GC sweep and
        several tests all depend on that shape.

        The arming itself is delegated to :meth:`_arm_requeue_cooldown`, which
        is TOTAL by construction: it is the only fallible work in this method
        and it runs ahead of the lock-table release, so an exception escaping
        it would strand this task's module locks.
        """
        self._dispatched.discard(task_id)
        self._early_start_claims.pop(task_id, None)
        self._dispatched_priority.pop(task_id, None)
        self._restored_holds.discard(task_id)
        # Consume this task's pending transient-cooldown stamp (task 3317 /
        # PRD contract C3).  UNCONDITIONAL and ahead of the `requeued` branch:
        # the cap-exhaust path records a transient requeue and then releases
        # with requeued=False, so a conditional pop would leave residue that
        # leaked into whatever armed next.
        armed_n = self._pending_transient_cooldown.pop(task_id, None)
        if requeued:
            self._arm_requeue_cooldown(task_id, armed_n)
        modules = self.lock_table.release(task_id)
        # Defensive: dispatch already settled this task's parks, so this only
        # clears parks installed after dispatch (e.g. a park rehydrated at
        # startup for a task that is already running).
        restored_pairs = self.lock_table.clear_parks_for(task_id)
        if modules:
            self._emit_lock_event(
                EventType.lock_released,
                task_id=task_id,
                modules=modules,
            )
        # Reconcile the predictor's live open-span map with the lock table,
        # UNCONDITIONALLY — including when `modules` was empty and no event was
        # emitted.  This call drops every lock the task holds, so nothing of its
        # may still be open afterwards; anything left is residue from a hold
        # whose release the history never saw.  Left in place it is not inert:
        # predicted_remaining would keep answering for the phantom, and as its
        # elapsed time grew would answer a floored 0.0 forever — the "overdue
        # holder" reading, which is a live actionable claim, about a task that
        # released hours ago.  The whole contract turns on callers telling 0.0
        # from None, so a permanent 0.0 is the worst output this API can give.
        self._hold_history.forget(task_id)
        # Settle any EASY-backfill grant (task 3823 / PRD C7) AFTER the release
        # has been recorded above, so the hold this judges is the one the
        # predictor just closed.
        self._settle_backfill_grant(task_id)
        self._emit_reservations_restored(restored_pairs)

    # --- Public liveness accessors (task 2235, W10-α) ---
    # Replace the Harness's direct reach-ins into Scheduler-private liveness
    # state (``_dispatched``, ``lock_table._held``, ``_requeue_history``) with
    # a stable public surface.  The Scheduler remains the single writer.

    def is_dispatched(self, tid: str) -> bool:
        """True iff *tid* is currently held in the in-flight dispatched set."""
        return tid in self._dispatched

    def note_workflow_cancelled(self, tid: str) -> None:
        """Stamp *tid* as just-cancelled, opening the reconcile grace window."""
        self._workflow_cancel_at[tid] = self._time_source()

    def clear_workflow_cancel(self, tid: str) -> None:
        """Clear *tid*'s cancel stamp, if any (no-op if absent)."""
        self._workflow_cancel_at.pop(tid, None)

    def workflow_cancel_recent(self, tid: str) -> bool:
        """Return True if *tid* has a workflow-cancel stamp within the grace window.

        Semantics (mirrors the former Harness._workflow_cancel_recent exactly):
          - No stamp (never cancelled / already pruned) → False.
          - Stamp exists AND now - stamp < _RECONCILE_CANCEL_GRACE_S → True
            (workflow's finally-block may still be writing state; skip).
          - Stamp exists AND now - stamp >= grace → False (stale; re-filing
            is safe — the stamp is lazily pruned by the sweep loop's next
            mid-run cycle via clear_workflow_cancel).
        """
        cancelled_at = self._workflow_cancel_at.get(tid)
        return (
            cancelled_at is not None
            and self._time_source() - cancelled_at < self._RECONCILE_CANCEL_GRACE_S
        )

    # --- Pre-enqueue MERGE-phase grace accessors (task 2753) ---
    # Mirror the workflow-cancel note/clear/query trio above.  The stamp marks
    # the window between ``_run_merge_phase`` entry and the durable-enqueue
    # boundary (merge_queued) — the pre-enqueue verify that a self-redeploy
    # must not cancel.  See ``_merge_phase_at`` init for the full rationale.

    def note_merge_phase_entered(self, tid: str) -> None:
        """Stamp *tid* as entering the pre-enqueue MERGE-phase window.

        Re-stamps from the scheduler's time source on each call (each
        REQUEUED retry re-runs a vulnerable pre-merge verify), so the grace
        tracks the most recent entry.
        """
        self._merge_phase_at[tid] = self._time_source()

    def clear_merge_phase(self, tid: str) -> None:
        """Clear *tid*'s merge-phase stamp, if any (no-op if absent)."""
        self._merge_phase_at.pop(tid, None)

    def merge_phase_grace_active(self, grace_secs: float) -> bool:
        """True iff some tracked task is inside the merge-phase grace window.

        Returns False when ``grace_secs <= 0`` (the grace is disabled — a
        byte-identical kill switch) or when no tracked task's stamp is younger
        than ``grace_secs``.  A per-task monotonic stamp makes the grace
        auto-expire: a workflow whose pre-merge rebase+verify hangs longer than
        ``grace_secs`` stops counting automatically, so a stuck merge can never
        veto the self-redeploy indefinitely.
        """
        if grace_secs <= 0:
            return False
        now = self._time_source()
        return any(
            now - stamp < grace_secs for stamp in self._merge_phase_at.values()
        )

    def is_actively_held(self, tid: str) -> bool:
        """True if *tid* is dispatched, holds a module lock, or was recently
        cancelled (still inside the reconcile grace window).

        The single public liveness check a reconcile sweep should use before
        acting on a task — folds together the three liveness signals the
        Scheduler owns so callers no longer reach into ``_dispatched`` /
        ``lock_table._held`` / the cancel-grace stamp individually.
        """
        return (
            tid in self._dispatched
            or self.lock_table.is_held(tid)
            or self.workflow_cancel_recent(tid)
        )

    # --- Startup gate (task 2235, W10-α) ---

    @property
    def started(self) -> bool:
        """True once ``finish_startup()`` has been called.

        ``acquire_next()`` asserts this before doing any work — a runtime
        check for the "startup reconcile sweeps run before the first
        dispatch tick" invariant.
        """
        return self._started

    # --- Hold-duration prediction (task 3822 / PRD task ζ, consumed by η) ---

    def predicted_hold(
        self, task: dict, *, modules: list[str] | None = None
    ) -> float | None:
        """Predicted lock-hold duration (seconds) for *task*, or None.

        Takes the TASK, not a module list, on purpose: ``_get_modules`` applies
        the ``lock_depth`` coarsening, the deterministic-task short-circuit and
        the ``task-<id>`` fallback, so it is the only thing that produces the
        keys the lock layer — and therefore the history — actually uses.  A
        caller splitting paths its own way would key the history on strings
        that never appear in a lock event.

        **None means NO PREDICTION** — too few observed holds on this task's
        modules to say anything.  A caller (task η deciding whether a backfill
        is worth the wait) MUST refuse on None rather than substitute a
        default: 0.0, a global mean or a configured "typical" hold would all
        read as a confident answer the evidence does not support.  The measured
        basis for that caution is
        plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md:116-126
        — every static-attribute predictor scored WORSE than the test-set mean
        (R² -0.22 to -0.82); only module hold history scored positive.

        *modules* lets a caller that has ALREADY computed ``_get_modules(task)``
        hand the result back instead of having it re-derived — the scored
        dispatch loop has it in hand before it asks.  It must be exactly that
        output: a hand-split path list would key the history on strings that
        never appear in a lock event, which is the failure the task-taking
        signature exists to prevent, so this is a caching parameter and not an
        invitation to supply a different module set.
        """
        return self._hold_history.predicted_hold(
            self._get_modules(task) if modules is None else modules
        )

    def predicted_remaining(self, holder: str) -> float | None:
        """Predicted seconds *holder* will keep its locks, or None.

        Reads the Scheduler's own wall clock (``_wall_now``) rather than taking
        a ``now`` argument: hold starts are wall-clock POSIX seconds, comparable
        with the ISO timestamps in the event log, and a caller passing a
        monotonic reading would get a remainder computed across two unrelated
        epochs.

        **None means NO PREDICTION** — *holder* holds nothing, or its modules
        are below ``min_samples``.  It is NOT the same answer as 0.0, which
        means "predicted to have finished already, and hasn't": that is a live
        fact about an overdue holder and the one signal a waiting caller most
        needs.  η must keep them apart.
        """
        return self._hold_history.predicted_remaining(
            holder, now=self._wall_now().timestamp()
        )

    # --- EASY-backfill admission through parks (task 3823 / PRD task η, C7) ---

    def _provable_assembly_delay(self, owner: str) -> float:
        """Seconds *owner*'s park is PROVABLY still waiting to assemble.

        C7's right-hand side: ``min`` over *owner*'s still-blocked park modules
        of ``max(0, predicted_hold(holder) - elapsed_hold)``.  This is the gap a
        park has to lend a backfiller, so every ambiguity here resolves toward
        the SMALLER number — the one that admits fewer candidates.

        Three deliberate choices, each in the safe direction:

        * **MIN over modules, not max.**  *owner* cannot assemble until EVERY
          parked module frees, so the max is its TRUE wait.  But the true wait
          is not a *provable* wait: only the soonest-freeing module is
          guaranteed still to be blocked for that long, and the number is spent
          admitting somebody else through.  The min is a provable lower bound;
          lending the max would lend time no single observation supports.
        * **An empty blocked set is 0.0.**  Nothing is holding *owner* back —
          it can assemble on the next tick — so there is no gap at all, and
          admission must refuse rather than treat "not waiting" as "patient".
        * **A holder with no prediction contributes 0.0**, which drives the
          whole result to 0.0.  "Provable" is in the name.  Skipping the
          unpredictable module instead would let the one well-evidenced module
          certify the entire park — the empty-history-certifies-structure
          failure the PRD forbids by name, and the reason
          :meth:`predicted_remaining` returns None instead of a default.

        ``0.0`` from an OVERDUE holder (predicted to have finished and hasn't)
        and ``0.0`` from an unpredictable one are the same answer here — both
        refuse — but they reach it by different branches on purpose, so ζ's
        ``0.0 != None`` distinction survives in the layer that owns it.

        A READ: mutates neither the lock table nor scheduler state.  Basis:
        plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md:116-126
        — module hold history is the only predictor with positive R², so it is
        the only thing this arithmetic is allowed to rest on.

        MEMOIZED for the duration of one scored scan (see
        :class:`_BackfillScanCache`), because every candidate in a tick asks
        the same question of the same unchanged state.  Outside a scan the
        answer is computed exactly, so the memo can never be the reason two
        callers disagree.
        """
        cache = self._backfill_scan_cache
        if cache is None:
            return self._compute_provable_assembly_delay(owner)
        if owner not in cache.delays:
            cache.delays[owner] = self._compute_provable_assembly_delay(owner)
        return cache.delays[owner]

    def _snapshot_parks_for_backfill(self) -> dict[str, dict]:
        """``lock_table.snapshot_parks()``, read at most once per scored scan.

        The map is rebuilt from every park stack on each call, and admission
        asks for it once per blocking owner per candidate.  Uncached outside a
        scan, for the same reason the delay memo is.
        """
        cache = self._backfill_scan_cache
        if cache is None:
            return self.lock_table.snapshot_parks()
        if cache.parks is None:
            cache.parks = self.lock_table.snapshot_parks()
        return cache.parks

    def _compute_provable_assembly_delay(self, owner: str) -> float:
        """The uncached arithmetic behind :meth:`_provable_assembly_delay`."""
        park_modules = self._snapshot_parks_for_backfill().get(owner, {}).get('modules', [])
        if not park_modules:
            return 0.0
        blocked = self.lock_table.blocking_holders(park_modules, exclude_task=owner)
        if not blocked:
            # Every parked module is free — owner can assemble now.
            return 0.0
        gap: float | None = None
        for holders in blocked.values():
            # The module regains headroom when its SOONEST holder releases.
            module_gap: float | None = None
            for holder in holders:
                remaining = self.predicted_remaining(holder)
                if remaining is None:
                    # Explicit branch, never ``or``: ``0.0 or x`` would silently
                    # discard a legitimate overdue-holder zero and read as the
                    # unpredictable case, collapsing two different facts.
                    return 0.0
                if module_gap is None or remaining < module_gap:
                    module_gap = remaining
            if module_gap is None:
                return 0.0
            if gap is None or module_gap < gap:
                gap = module_gap
        return 0.0 if gap is None else gap

    def _backfill_admission(
        self, task_id: str, task: dict, modules: list[str]
    ) -> _BackfillGrant | None:
        """C7's predicate: may *task_id* be admitted through the parks blocking it?

        Returns a :class:`_BackfillGrant` on admit, ``None`` on refuse.  A PURE
        DECISION — it mutates neither the lock table nor scheduler state, and
        it takes no lock.  The caller must still call ``try_acquire`` with
        ``admitted_parks=frozenset(grant.park_owners)``; that call, on live
        state, is the ACTING BASIS (INV-3).  Nothing read here is authoritative
        by the time the lock is taken, which is why a wrong admit costs a
        failed acquire rather than a double-held module.

        The clauses, in the order they are cheapest to refuse on::

            backfill_enabled                                    (kill switch)
            park_owners_blocking(c) is non-empty        (C7: c.modules ∩ M ≠ ∅)
            predicted_hold(c) is not None            (an empty history REFUSES)
            for every blocking owner p:
                park_age(p) is known and <= backfill_max_park_age_secs
                predicted_hold(c) * safety <= provable_assembly_delay(p)

        The owner loop is a CONJUNCTION, deliberately: acquisition has to
        bypass every blocking park to dispatch, so "find one willing lender"
        would admit a candidate that then fails to acquire — churn with no
        dispatch, and a grant event describing a borrow that never happened.

        ``<=`` and ``age > cutoff`` are the operators C7 specifies; both
        boundaries have their own test because an off-by-one in either would
        show up in production only as slightly-different backfill volume.

        Refusals are logged at DEBUG with a distinct reason, never emitted as
        events: a refusal is the ordinary outcome for every parked module on
        every tick, and per-refusal events would be exactly the storm INV-4
        forbids.  Grants are rare and DO get an event.
        """
        if not self.config.backfill_enabled:
            logger.debug('backfill refuse task=%s reason=disabled', task_id)
            return None

        owners = self.lock_table.park_owners_blocking(task_id, modules)
        if not owners:
            # Free, or blocked by a real HOLDER — either way there is no park
            # to borrow a gap from and the ordinary try_acquire outcome stands.
            logger.debug('backfill refuse task=%s reason=not_park_blocked', task_id)
            return None

        # ``modules`` is the caller's ``_get_modules(task)`` output — the same
        # list this method normalizes below — so it is handed through rather
        # than re-derived per candidate per tick.
        predicted = self.predicted_hold(task, modules=modules)
        if predicted is None:
            # REFUSE on no prediction, never substitute a default: an empty or
            # thin history certifies structure, not capability.  See
            # predicted_hold's own docstring — the producer mandates this.
            logger.debug('backfill refuse task=%s reason=no_hold_samples', task_id)
            return None

        bound = predicted * self.config.backfill_safety_factor
        now = self._wall_now()
        tightest_gap: float | None = None
        for owner in owners:
            age = self.lock_table.park_age_secs(owner, now=now)
            if age is None:
                # Unknown age must refuse.  Reading it as "brand new" would
                # make a corrupt stamp the most permissive state in the system.
                logger.debug(
                    'backfill refuse task=%s reason=park_age_unknown owner=%s',
                    task_id, owner,
                )
                return None
            if age > self.config.backfill_max_park_age_secs:
                logger.debug(
                    'backfill refuse task=%s reason=park_too_old owner=%s age=%.0fs '
                    'cutoff=%.0fs',
                    task_id, owner, age, self.config.backfill_max_park_age_secs,
                )
                return None
            delay = self._provable_assembly_delay(owner)
            if delay <= 0.0:
                # The park is waiting on nothing — it assembles next tick, so
                # any time borrowed here comes straight out of its own dispatch.
                logger.debug(
                    'backfill refuse task=%s reason=no_provable_gap owner=%s',
                    task_id, owner,
                )
                return None
            if bound > delay:
                logger.debug(
                    'backfill refuse task=%s reason=predicted_hold_exceeds_gap '
                    'owner=%s predicted=%.1fs bound=%.1fs gap=%.1fs',
                    task_id, owner, predicted, bound, delay,
                )
                return None
            if tightest_gap is None or delay < tightest_gap:
                tightest_gap = delay

        depth = self.config.lock_depth
        return _BackfillGrant(
            task_id=task_id,
            modules=tuple(normalize_lock(m, depth) for m in modules),
            park_owners=tuple(owners),
            predicted_hold=predicted,
            safety_factor=float(self.config.backfill_safety_factor),
            admission_bound=bound,
            # The TIGHTEST gap actually borrowed, not the first or the widest:
            # it is the one the candidate has to fit inside for every blocking
            # park at once, so it is the number settlement should be judged
            # against.
            provable_assembly_delay=tightest_gap if tightest_gap is not None else 0.0,
        )

    def _record_backfill_grant(self, grant: _BackfillGrant) -> None:
        """Stamp, store and announce a grant that actually became a dispatch.

        Called only after the second ``try_acquire`` has SUCCEEDED, which is
        why ``granted_at`` is stamped here rather than in the predicate: the
        realized hold must be measured from the moment the lock was taken, and
        an admission that the lock layer refused has no realized hold at all.

        Unlike a refusal — the ordinary per-tick outcome, logged at DEBUG and
        never emitted — a grant is rare and gets an event, because the whole
        point of C7 is that the modelled overstay rate becomes measurable
        instead of assumed.
        """
        stamped = replace(grant, granted_at=self._wall_now().timestamp())
        if (
            len(self._backfill_grants) >= _BACKFILL_GRANTS_MAX
            and stamped.task_id not in self._backfill_grants
        ):
            # dict preserves insertion order, so the first key is the oldest.
            self._backfill_grants.pop(next(iter(self._backfill_grants)), None)
        self._backfill_grants[stamped.task_id] = stamped
        if self.event_store:
            self.event_store.emit(
                EventType.park_backfill_granted,
                task_id=stamped.task_id,
                data={
                    'predicted_hold': stamped.predicted_hold,
                    'safety_factor': stamped.safety_factor,
                    'admission_bound': stamped.admission_bound,
                    'provable_assembly_delay': stamped.provable_assembly_delay,
                    'park_owners': list(stamped.park_owners),
                    'modules': list(stamped.modules),
                },
            )

    def _settle_backfill_grant(self, task_id: str) -> None:
        """Judge a back-filled hold against the bound its admission promised.

        POPS the grant, so a release called twice (it is, defensively, on some
        cleanup paths) cannot count one breach twice and quietly inflate the
        rate that drives the escalation.  A task that never back-filled has no
        grant and settles to nothing.

        ``realized > admission_bound`` is the breach test: the bound is the
        promise, and landing exactly on it is the best outcome a prediction
        can have — counting that as a breach would inflate the very rate the
        safety factor is meant to be retuned from.

        Emitted directly rather than through ``_emit_lock_event``: that
        chokepoint is contractually the single writer for ``lock_acquired`` /
        ``lock_released`` and rejects any other event type.

        Not hooked into ``release_subset``.  A partial release does not end the
        hold, so settling there would report a realized duration that has not
        finished happening.

        EVERY settlement is sampled into the rate window and re-checks the
        escalation, not just the breaches: a clean settlement is what fills the
        window past ``_BACKFILL_OVERSTAY_MIN_GRANTS`` in a burst that started
        with breaches, and checking only on breaches would leave an
        already-over-threshold sample unreported until the next one.  It also
        means a clean run can carry the rate back DOWN through the threshold,
        which a breach-only sampler could never observe.
        """
        grant = self._backfill_grants.pop(task_id, None)
        if grant is None:
            return
        realized = self._wall_now().timestamp() - grant.granted_at
        breached = realized > grant.admission_bound
        self._record_backfill_outcome(breached)
        if not breached:
            self._maybe_escalate_backfill_overstay_rate()
            return
        overstay = realized - grant.admission_bound
        logger.info(
            'backfill overstay task=%s realized=%.1fs bound=%.1fs over=%.1fs '
            '(predicted=%.1fs x%.2f)',
            task_id, realized, grant.admission_bound, overstay,
            grant.predicted_hold, grant.safety_factor,
        )
        if self.event_store:
            self.event_store.emit(
                EventType.park_backfill_overstay,
                task_id=task_id,
                data={
                    'predicted_hold': grant.predicted_hold,
                    'safety_factor': grant.safety_factor,
                    'admission_bound': grant.admission_bound,
                    'realized_hold': realized,
                    'overstay_secs': overstay,
                    'park_owners': list(grant.park_owners),
                    'modules': list(grant.modules),
                },
            )
        self._maybe_escalate_backfill_overstay_rate()

    def _record_backfill_outcome(self, breached: bool) -> None:
        """Sample one settled grant into the bounded overstay-rate window.

        Drops the whole sample when ``backfill_safety_factor`` has moved since
        it started accumulating.  The factor is a green-tier reloadable leaf,
        so an operator acting on the L1 retunes it live — and every outcome in
        the window was produced under the OLD factor, against bounds that no
        longer exist.  Keeping them would re-file an L1 blaming a mis-tune the
        operator already fixed, on a rate they have no way to clear.  Read from
        ``self.config`` at settlement time (a pull), matching the house
        contract for every reloadable consumer here, so no reload hook has to
        exist for this to work.
        """
        factor = float(self.config.backfill_safety_factor)
        if factor != self._backfill_outcomes_factor:
            logger.info(
                'backfill_safety_factor changed %s -> %s — discarding the %d '
                'outcome(s) sampled under the old factor',
                self._backfill_outcomes_factor, factor, len(self._backfill_outcomes),
            )
            self._backfill_outcomes.clear()
            self._backfill_outcomes_factor = factor
        self._backfill_outcomes.append(breached)

    def _maybe_escalate_backfill_overstay_rate(self) -> None:
        """File one L1 when the overstay RATE stays well above the modelled one.

        A rate, not a per-breach alarm.  Individual overstays are the model
        working as designed — it was fitted to cover 80% of realized durations,
        not all of them — so an event each would be the storm INV-4 forbids.
        What is actionable is a SUSTAINED rate several times the measured
        7-9%: that means the predictor has drifted or the factor is wrong.

        Measured over the BOUNDED settlement window, so the claim is about the
        current regime.  The window floor matters as much as the threshold:
        without it the first back-filled dispatch that ran long would file an
        L1 claiming a 100% overstay rate.

        Deduped on ``has_open_l1`` so a sustained mis-tune produces one open
        escalation per episode rather than one per release, and best-effort
        throughout — a missing queue is a warning, and any failure is
        swallowed, because a release that raised because escalation filing
        failed would strand the task's locks and turn a reporting problem into
        a dispatch outage.
        """
        settled = len(self._backfill_outcomes)
        if settled < _BACKFILL_OVERSTAY_MIN_GRANTS:
            return
        breaches = sum(self._backfill_outcomes)
        rate = breaches / settled
        if rate < _BACKFILL_OVERSTAY_RATE_THRESHOLD:
            return
        if self.escalation_queue is None:  # bare-Scheduler unit tests stay green
            logger.warning(
                'backfill overstay rate is %.0f%% (%d of the last %d settled '
                'grants) but no escalation_queue is wired — skipping rate '
                'escalation',
                rate * 100, breaches, settled,
            )
            return
        try:
            if self.escalation_queue.has_open_l1(_BACKFILL_OVERSTAY_SENTINEL):
                return  # dedup: one open L1 per episode
            from escalation.models import Escalation

            factor = self.config.backfill_safety_factor
            esc = Escalation(
                id=self.escalation_queue.make_id(_BACKFILL_OVERSTAY_SENTINEL),
                task_id=_BACKFILL_OVERSTAY_SENTINEL,
                agent_role='orchestrator-scheduler',
                severity='blocking',
                category='risk_identified',
                summary=(
                    f'EASY-backfill overstay rate {rate * 100:.0f}% '
                    f'({breaches} of the last {settled} settled grants) — '
                    f'well above the modelled 7-9% at safety x2.5'
                )[:200],
                detail=(
                    f'{breaches} of the last {settled} settled backfill '
                    f'grants held their locks LONGER than the bound their '
                    f'admission promised — a measured overstay rate of '
                    f'{rate * 100:.0f}%, against a threshold of '
                    f'{_BACKFILL_OVERSTAY_RATE_THRESHOLD * 100:.0f}%.\n\n'
                    f'The rate is measured over a rolling window of the last '
                    f'{_BACKFILL_OUTCOME_WINDOW} settled grants, and the window '
                    f'is DISCARDED when backfill_safety_factor changes — so '
                    f'this figure describes the current tuning, and retuning '
                    f'below starts a fresh sample rather than leaving a stale '
                    f'rate to re-file this escalation.\n\n'
                    f'The parking model measured 7-9% overstay at '
                    f'backfill_safety_factor x2.5 '
                    f'(plans/evidence/scheduler-scoring-2026-08-06/'
                    f'PARKING_MODEL_REPORT.md:254-255).  The factor is '
                    f'currently {factor}.  A sustained rate several times the '
                    f'modelled one means either the hold-duration predictor '
                    f'has drifted from the workload it was fitted to, or the '
                    f'factor is too low for this workload.\n\n'
                    f'REMEDY: raise backfill_safety_factor toward the measured '
                    f'x2.9 upper bracket (the multiplier that covered 80% of '
                    f'realized durations in the dark-factory sample; reify '
                    f'measured x2.0).  It is a green-tier reloadable leaf, so '
                    f'this is a live retune via reload_config — no restart.  '
                    f'backfill_enabled=false is the kill switch if backfill '
                    f'needs to stop entirely while this is investigated.\n\n'
                    f'Per-grant evidence is in the park_backfill_granted and '
                    f'park_backfill_overstay events, which carry predicted and '
                    f'realized hold side by side.'
                ),
                suggested_action='retune_backfill_safety_factor',
                level=1,
            )
            self.escalation_queue.submit(esc)
            logger.warning('Filed L1 backfill-overstay-rate escalation %s', esc.id)
        except Exception:
            logger.warning(
                'Failed to file backfill-overstay-rate escalation', exc_info=True
            )

    def _emit_lock_event(
        self,
        event_type: EventType,
        *,
        task_id: str,
        modules: list[str],
        **extra,
    ) -> None:
        """The ONE writer for ``lock_acquired`` / ``lock_released`` events.

        Every lock event both (a) feeds the in-process hold-history predictor
        and (b) lands in the event store, in that order and from this one
        place.  Splitting them across call sites is what INV-5 forbids: a site
        that emitted without feeding would leave the event stream complete —
        so nothing would look broken — while the live history silently drifted
        from what ``seed_from_event_store`` would reconstruct off the same
        stream.  test_lock_event_emit_site_guard.py enforces the single site
        structurally, by AST scan.

        The predictor is fed even when ``self.event_store`` is None: the
        Harness runs a store-less Scheduler through construction and the store
        is attached later, and holds observed in that window are real.

        Being the one writer is necessary but not sufficient for the predictor
        to see every hold — a site that acquires locks without calling this at
        all is invisible to both halves of INV-5 at once, so the drift never
        shows up as a seed/live disagreement.  ``try_acquire_additional`` on the
        plan-refinement path was exactly that gap and now routes through here;
        the release half is reconciled by ``HoldHistory.forget`` in
        ``release()``, which catches any hold whose release this never saw.

        Timestamps come from ``self._wall_now()`` — the injectable WALL clock,
        not ``_time_source`` (monotonic).  Durations must be comparable with
        the ISO-8601 timestamps ``EventStore.emit`` writes, which the seed
        parses back into POSIX seconds; a monotonic reading has no epoch
        relation and would produce nonsense the moment the two feeds mixed.

        *extra* is merged into the event payload verbatim (``priority`` for an
        acquire, ``reason`` for a partial release), so each site's payload is
        preserved byte-for-byte.  The one addition is derived here, from the
        lock table: a ``lock_acquired`` of a task that is currently a
        successor carries ``successor_of``, its predecessor, whichever path
        acquired the locks.

        Each branch names its ``EventType`` constant LITERALLY rather than
        forwarding the ``event_type`` parameter into ``emit``.  That is not
        redundancy to tidy away: it is what lets the AST guard see that each
        lock event has exactly one emit site, and it puts the constant right
        next to the ``observe_*`` call that must always accompany it.
        Forwarding the parameter would make both constants invisible to the
        scan, and the guard would pass with zero sites found.
        """
        at = self._wall_now().timestamp()
        data = {'modules': modules, **extra}
        if event_type == EventType.lock_acquired:
            relation = self.lock_table.successor_relation(task_id)
            if relation is not None and relation.successor == task_id:
                data['successor_of'] = relation.predecessor
            self._hold_history.observe_acquired(task_id, modules, at=at)
            if self.event_store:
                self.event_store.emit(
                    EventType.lock_acquired, task_id=task_id, data=data,
                )
        elif event_type == EventType.lock_released:
            self._hold_history.observe_released(task_id, modules, at=at)
            if self.event_store:
                self.event_store.emit(
                    EventType.lock_released, task_id=task_id, data=data,
                )
        else:
            # Loud, not fail-soft: a caller routing some third event through
            # the lock chokepoint would have its payload emitted while the
            # predictor saw nothing, which is precisely the drift INV-5 forbids.
            raise ValueError(f'_emit_lock_event: not a lock event: {event_type!r}')

    def finish_startup(self) -> None:
        """Mark startup complete, allowing ``acquire_next()`` to run.

        Callers (the Harness main-loop bootstrap, and Scheduler-only test
        factories that drive ``acquire_next()`` directly) must call this
        once their startup reconcile sweeps have finished.  Idempotent.

        This is also where the hold-history predictor is seeded from the
        durable event log.  It cannot happen in ``__init__``: the Harness
        builds the Scheduler with ``event_store=None`` and attribute-injects
        the store afterwards (harness.py:2121-2122), so a constructor seed
        would read None and leave the predictor permanently empty.
        ``seed_from_event_store`` is itself seed-once and fail-soft, which is
        what keeps this call safe under the idempotence promise above.
        """
        self._started = True
        if self.event_store:
            self._hold_history.seed_from_event_store(self.event_store)

    async def seed_first_eligible(self) -> None:
        """Start-up step: seed the first-eligible table once per project, before the first tick.

        The planning rules live in first_eligible_seed.py
        (plans/priority-at-later-gates-prd.md §6.2).  A raise, from the task
        read, the dispatch history (absent, or unreadable) or the store,
        leaves the project unseeded.  Ticks of that run still stamp, and the
        next start's seed moves those stamps earlier where older evidence
        exists (eligibility_clock.py::EligibilityClock.seed).
        """
        if self._eligibility.first_eligible_seeded:
            return
        if self.event_store is None:
            raise RuntimeError('first_eligible seed: no event store holds the dispatch history; nothing seeded')
        tasks = await self.get_tasks(statuses=ACTIVE_TASK_STATUSES, distinguish_failure=True)
        if tasks is None:
            raise RuntimeError('first_eligible seed: the active task read failed; nothing seeded')
        dispatches = await asyncio.to_thread(first_dispatches, self.event_store.db_path)
        stamps = seed_stamps(self._eligibility.anchors(), tasks, dispatches)
        counts = self._eligibility.seed(stamps, now=self._wall_now())
        logger.info(
            'first_eligible seed for %s: wrote %d row(s): eligibility_anchor=%d '
            'dispatch_event=%d updated_at=%d',
            self._project_root, sum(counts.values()),
            counts[SeedSource.ELIGIBILITY_ANCHOR], counts[SeedSource.DISPATCH_EVENT],
            counts[SeedSource.UPDATED_AT],
        )

    async def aclose(self) -> None:
        """Stop the scheduler's background work; call once at shutdown."""
        await self.work_product.aclose()

    # --- Retry cap (per-task REQUEUED counter) ---

    def record_requeue(
        self,
        task_id: str,
        *,
        phase: str,
        reason: str,
        detail: str,
        run_id: str,
        cost_usd: float,
        counts_against_cap: bool = True,
        api_error_status: int | None = None,
        requeue_cause: RequeueCause = RequeueCause.UNCLASSIFIED,
    ) -> int:
        """Append a requeue record and return the new *genuine* cumulative count.

        THREE routes, in precedence order:

        1. ``counts_against_cap=False`` (task 2988, PRD ε / W3) — a
           NON-COUNTING requeue: recorded in ``_requeue_history`` (so the
           attempt timeline is preserved for a later genuine failure's
           cap-exhaust report) but increments NEITHER counter, so it can
           never trip ``config.requeue_cap`` OR ``config.transient_requeue_cap``.
           This route is table-driven from ``BlockDisposition.counts_against_
           requeue_cap`` (threaded through TerminalReport -> TaskReport ->
           here), and it is decided FIRST — a non-counting reason that also
           happens to look transient (5xx) is still history-only.  The loud
           signal for the WarmLanePoolExhausted case that drives this route is
           the pool-level structural-exhaustion L2, NOT a per-task retry-cap
           escalation.
        2. Transient API requeue (a server-side HTTP 5xx), resolved by
           ``transient_api_error_status`` — routed to
           ``_transient_requeue_counts`` (feeds ``config.transient_requeue_cap``);
           does NOT increment the genuine ``_requeue_counts``.  This route is
           ALSO the sole writer of ``_pending_transient_cooldown[task_id]``
           (task 3317 / PRD contract C3), the consume-once stamp carrying this
           requeue's post-increment transient count to its arming; ``release``
           is its sole reader and pops it unconditionally.  As of task
           3315 (PRD contract C2 / INV-1) this classification is FIELD-FIRST
           on the structured *api_error_status* threaded here from
           ``TerminalReport -> TaskReport``, which every 5xx REQUEUED producer
           sets; the ``agent API error: HTTP <n>`` marker in *reason* is the
           defensive fallback for a reason that carries the marker without
           the field.
        3. Genuine requeue (the default) — increments ``_requeue_counts``
           (feeds ``config.requeue_cap``); behaves exactly as before.

        The record is appended to ``_requeue_history`` in ALL three routes so
        the cap-exhaust report shows the full attempt timeline.
        ``RequeueRecord.attempt`` is the overall chronological index
        (``len(history) + 1``) across all buckets, so the timeline is
        monotonic when the routes interleave.  Returns the genuine count
        (0 for a transient OR non-counting requeue on a fresh task).
        Backward-compatible: ``counts_against_cap`` defaults True, so every
        existing caller is unchanged.

        *requeue_cause* (task 6771) is the producer's structured cause, kept on
        the record in all three routes; ``trigger_retry_cap_exhausted`` reads
        the last record's onto the escalation's ``retry_cap_trip``.  The route
        taken is stamped on the record as its ``lane``, beside the resolved
        5xx ``server_error_status`` (task 3322), which is what the cap-exhaust
        breakdown counts.
        """
        history = self._requeue_history.setdefault(task_id, [])
        overall_attempt = len(history) + 1
        server_error_status = transient_api_error_status(
            reason, api_error_status=api_error_status,
        )
        if not counts_against_cap:
            # Route 1: history-only — neither counter moves.
            lane = RequeueLane.NON_COUNTING
        elif server_error_status is not None:
            lane = RequeueLane.TRANSIENT
            t_count = self._transient_requeue_counts.get(task_id, 0) + 1
            self._transient_requeue_counts[task_id] = t_count
            # Stamp the pending cooldown for THIS requeue (task 3317 / PRD C3).
            # Route 2 only — routes 1 and 3 deliberately leave no stamp, so
            # their arming stays flat.  Consumed by ``release``.
            self._pending_transient_cooldown[task_id] = t_count
        else:
            lane = RequeueLane.GENUINE
            g_count = self._requeue_counts.get(task_id, 0) + 1
            self._requeue_counts[task_id] = g_count
        history.append(
            RequeueRecord(
                attempt=overall_attempt,
                phase=phase,
                reason=reason,
                detail=detail,
                run_id=run_id,
                cost_usd=cost_usd,
                timestamp=time.time(),
                requeue_cause=requeue_cause,
                lane=lane,
                server_error_status=server_error_status,
            )
        )
        return self._requeue_counts.get(task_id, 0)

    def transient_requeue_count(self, task_id: str) -> int:
        """Return the number of transient API requeues recorded for *task_id*."""
        return self._transient_requeue_counts.get(task_id, 0)

    def requeue_history(self, task_id: str) -> list[RequeueRecord]:
        """Return a list copy of *task_id*'s ``RequeueRecord`` history.

        ``[]`` when the task has no recorded requeues.  The returned list is
        a copy — mutating it does not affect the scheduler's internal state.
        """
        return list(self._requeue_history.get(task_id, ()))

    def clear_requeue_count(self, task_id: str) -> None:
        """Clear the requeue counters and history for *task_id*.

        Invoked on a DONE outcome (task recovered) and at the end of
        ``trigger_retry_cap_exhausted`` (human-resolution starts from zero).
        """
        self._requeue_counts.pop(task_id, None)
        self._transient_requeue_counts.pop(task_id, None)
        self._requeue_history.pop(task_id, None)
        # Drop any un-armed cooldown stamp too (task 3317): it is keyed off a
        # count that no longer exists, so leaving it would arm a backoff sized
        # from a cleared history.
        self._pending_transient_cooldown.pop(task_id, None)
        # ...and the operator-facing snapshot entry for an ALREADY-armed
        # cooldown (task 3317 amend).  Both callers are TERMINAL for the
        # retry lane — DONE (task recovered) and cap-exhaust (task blocked,
        # awaiting a human) — so the task is by definition no longer waiting
        # to retry.  Pre-3317 the residue was invisible bookkeeping swept
        # within 30s; with the backoff the stale window stretches to 900s, and
        # `requeue_cooldowns` is now an operator-facing key whose entries read
        # as "this task is waiting to retry" (with a future `expires_at`).
        #
        # `_requeue_until` is deliberately NOT popped here.  It gates
        # DISPATCH, and dropping it would change behaviour: a task that
        # transiently requeued, completed DONE and is later REOPENED would
        # skip the remainder of its cooldown.  Leaving it is inert — the
        # status gate in `_eligible_for_dispatch` already refuses a
        # non-pending task, and `_gc_expired_cooldowns` sweeps it at the
        # deadline.  Popping only the meta keeps the documented lockstep
        # invariant (meta never OUTLIVES its deadline) strictly tighter, and
        # the GC's `.pop(..., None)` already tolerates the gap.
        self._requeue_cooldown_meta.pop(task_id, None)

    async def trigger_retry_cap_exhausted(
        self,
        task_id: str,
        *,
        run_id: str,
        cost_usd: float,
        escalation_queue=None,
        reports_dir: Path | None = None,
        cap: int | None = None,
    ) -> Path | None:
        """Handle cap exhaustion: write report, set blocked, submit L1 escalation.

        Args:
            task_id: Task whose requeue counter hit the cap.
            run_id: Orchestrator run for the report header + SQL hint.
            cost_usd: Cost for the current run's attempts (harness passes
                either the cumulative run-level cost or the current-attempt
                cost from the RunStore).
            escalation_queue: The shared ``EscalationQueue``; when None, the
                escalation step is skipped (tests inject a stub or None).
            reports_dir: Where to write the markdown report.  Defaults to
                ``<project_root>/data/orchestrator/retry_cap_reports/``.
            cap: The cap that actually fired.  Defaults to
                ``config.requeue_cap`` (backward compatible).  Pass
                ``config.transient_requeue_cap`` when the transient ceiling
                fired so the report/event/escalation show the correct cap.

        Returns the report path written, or None when writing fails.
        """
        history = list(self._requeue_history.get(task_id, ()))
        cap = cap if cap is not None else self.config.requeue_cap
        n_attempts = len(history)
        last_reason = history[-1].reason if history else 'unknown'
        # The requeue that crossed the ceiling (a non-counting one never can).
        last_cause = history[-1].requeue_cause if history else RequeueCause.UNCLASSIFIED
        # Per-lane breakdown, counted from the lane record_requeue stamped, so
        # the triaging engineer sees which ceiling fired and how many of each
        # kind accumulated.
        n_transient = sum(1 for r in history if r.lane is RequeueLane.TRANSIENT)
        n_genuine = sum(1 for r in history if r.lane is RequeueLane.GENUINE)
        n_non_counting = n_attempts - n_transient - n_genuine
        outage = _ProviderOutage.from_history(history)

        if reports_dir is None:
            reports_dir = (
                Path(self.config.project_root)
                / 'data' / 'orchestrator' / 'retry_cap_reports'
            )
        report_path: Path | None = None
        try:
            reports_dir.mkdir(parents=True, exist_ok=True)
            report_path = reports_dir / f'{task_id}_{run_id}.md'
            report_path.write_text(
                _render_retry_cap_report(
                    task_id=task_id,
                    run_id=run_id,
                    cap=cap,
                    history=history,
                    cost_usd=cost_usd,
                    outage=outage,
                )
            )
        except Exception:
            logger.exception(
                'Failed to write retry-cap report for task %s (run %s)',
                task_id, run_id,
            )
            report_path = None

        # Best-effort set blocked BEFORE escalating so a resume-on-L1 flow
        # (pending→unblock) doesn't race an acquire.
        try:
            await self.set_task_status(task_id, 'blocked')
        except Exception:
            logger.exception(
                'Failed to set task %s status to blocked on retry-cap exhaust',
                task_id,
            )

        if self.event_store:
            self.event_store.emit(
                EventType.retry_cap_exhausted,
                task_id=task_id,
                cost_usd=cost_usd,
                data={
                    'requeue_count': n_attempts,
                    'cap': cap,
                    'last_reason': last_reason[:200],
                    'requeue_cause': last_cause.value,
                    'report_path': str(report_path) if report_path else '',
                    'n_genuine': n_genuine,
                    'n_transient': n_transient,
                    'server_error_statuses': (
                        outage.event_statuses() if outage is not None else {}
                    ),
                },
            )

        if escalation_queue is not None:
            try:
                from escalation.models import Escalation, RetryCapTripFacts
                outage_clause = (
                    f'provider outage: {outage.distribution()}; '
                    if outage is not None else ''
                )
                summary = (
                    f'Retry cap hit: {n_attempts} REQUEUED iterations '
                    f'({n_genuine} genuine/{n_transient} transient, cap={cap}); '
                    f'{outage_clause}last reason: {last_reason[:120]}'
                )
                detail_lines = [
                    f'Task {task_id} exceeded requeue cap after {n_attempts} '
                    f'REQUEUED outcomes '
                    f'({n_genuine} genuine, {n_transient} transient; cap={cap}).',
                ]
                if n_non_counting:
                    detail_lines.append(
                        f'Non-counting requeues (history only): {n_non_counting}',
                    )
                if outage is not None:
                    detail_lines.append(
                        f'Provider outage (HTTP status per transient requeue): '
                        f'{outage.distribution()}',
                    )
                detail_lines.extend([
                    f'Run: {run_id}',
                    f'Cost-to-date: ${cost_usd:.2f}',
                    f'Last reason: {last_reason}',
                ])
                if outage is not None:
                    detail_lines.append(f'Last provider error: {outage.last_error_tail()}')
                if report_path is not None:
                    detail_lines.append(f'See report: {report_path}')
                esc = Escalation(
                    id=escalation_queue.make_id(task_id),
                    task_id=task_id,
                    agent_role='orchestrator',
                    severity='blocking',
                    category='retry_cap_exhausted',
                    summary=summary[:200],
                    detail='\n'.join(detail_lines),
                    suggested_action='investigate_and_retry',
                    level=1,
                    retry_cap_trip=RetryCapTripFacts(
                        requeue_cause=last_cause.value,
                        cap=cap,
                        requeue_count=n_attempts,
                    ),
                )
                escalation_queue.submit(esc)
            except Exception:
                logger.exception(
                    'Failed to submit L1 escalation for task %s retry-cap exhaust',
                    task_id,
                )

        self.clear_requeue_count(task_id)
        return report_path

    def _write_module_cache(self, task_id: str, modules: list[str]) -> list[str]:
        """The ONLY call site that assigns into ``self._module_cache``.

        Every derive-and-cache path (``_get_modules``, both the success and
        acquire-failure branches of ``handle_blast_radius_expansion``,
        ``seed_modules``) routes through here so the cache has a single
        writer.  Before task 2122, ``_get_modules`` derived
        without caching while ``handle_blast_radius_expansion`` and
        ``Harness._tag_task_modules`` each wrote ``_module_cache`` directly —
        three independent writers that could diverge.  The terminal/redispatch
        eviction sweep's ``self._module_cache.pop(tid_str, None)`` is a
        delete, not a write, and does not violate this invariant.
        """
        self._module_cache[task_id] = modules
        return modules

    def _get_modules(self, task: dict) -> list[str]:
        """Extract module list from task metadata, normalized for locking.

        Priority: deterministic short-circuit > in-memory cache > metadata.files
        > fallback ``task-<id>``.

        Deterministic tasks (I4/B12): return ``[]`` immediately so
        ``acquire_next`` acquires an empty lock set for gate tasks.  A gate has
        no file scope; the synthetic ``task-<id>`` fallback would spuriously
        block the strand and degenerate-branch reapers.  Returning ``[]``
        makes ``lock_table.try_acquire`` hold an empty set (no conflicts),
        while leaving dispatch eligibility (``_deps_satisfied``) unchanged.
        """
        # I4/B12: deterministic (gate) tasks must not hold any module lock.
        if self.is_deterministic(task):
            return []

        task_id = str(task.get('id', ''))
        # Check in-memory cache first (survives metadata update failures)
        if task_id in self._module_cache:
            return self._module_cache[task_id]
        derived = self._modules_from_files(task)
        if derived:
            return self._write_module_cache(task_id, derived)
        if task_id not in self._fallback_warned:
            logger.warning(
                'Task %s: no module metadata found — using fallback lock task-%s',
                task_id,
                task_id or 'unknown',
            )
            self._fallback_warned.add(task_id)
        return _fallback_modules(task_id)

    def _peek_modules(self, task: dict) -> list[str]:
        """:meth:`_get_modules`'s answer, writing neither its memo nor its fallback warning.

        For the early-start selection, which writes nothing but its claim (PRD
        invariant 12): a memo written for a task the ordinary pass never
        derived would fix its keys against a later ``metadata.files`` change.
        """
        if self.is_deterministic(task):
            return []
        task_id = str(task.get('id', ''))
        if task_id in self._module_cache:
            return self._module_cache[task_id]
        return self._modules_from_files(task) or _fallback_modules(task_id)

    def _modules_from_files(self, task: dict) -> list[str]:
        """*task*'s lock keys derived from ``metadata.files``; empty when it lists none that derive."""
        metadata = task.get('metadata') or {}
        files = metadata.get('files', []) if isinstance(metadata, dict) else []
        if not isinstance(files, list) or not files:
            return []
        task_id = str(task.get('id', ''))
        return derive_modules(files, self.config.lock_depth, task_id=task_id)

    def seed_modules(self, task_id: str, files: list[str]) -> list[str]:
        """Public entry point for the harness module-tagger.

        Derives modules from *files* via ``derive_modules`` (the α strip
        applies) and, when non-empty, writes them through the single
        cache-writing seam (``_write_module_cache``).  An empty derivation
        (an all-directory charter) is NOT cached — parity with
        ``_get_modules``'s fall-through to the task-<id> fallback.
        """
        derived = derive_modules(files, self.config.lock_depth, task_id=task_id)
        if derived:
            self._write_module_cache(task_id, derived)
        return derived
