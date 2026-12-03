"""Escalation MCP server — FastMCP tools for agents and handlers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TypeVar, assert_never, cast

from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_headers
from pydantic import Field, ValidationError
from shared.branch_names import bare_queued_branch_id, canonical_queued_branch_name
from shared.escalation_project_scope import escalation_project_for
from shared.eval_lane import eval_lane_provenance

# Fully qualified rather than `from shared import ...`: the module is
# deliberately NOT re-exported from shared/__init__, so `import shared` does
# not pull fastmcp into every consumer of the base layer.
from shared.markup_residue_custody import (
    ResidueCall,
    log_unpreserved_residue,
    residue_prose,
)
from shared.mcp_markup_middleware import (
    FACT_MARKUP_DETECTED,
    MARKUP_RECURRENCE_ROUTING,
    MARKUP_RESIDUE_ERROR_TYPES,
    MARKUP_STORM_ERROR_TYPE,
    HostAttribution,
    MarkupGuardMiddleware,
    RepairPolicy,
    residue_header_lines,
)
from shared.mcp_missing_arguments import MissingArgumentMiddleware
from shared.merge_state import CANCEL_STATES, MergeReason, MergeState
from shared.storm_counter import StormCounter
from shared.task_runtime_state import TaskRuntimeEntry, TaskRuntimeSnapshot
from shared.uuid_prefix_guard import (
    FACT_UUID_PREFIX_DETECTED,
    STORM_COUNTED_OUTCOMES,
    PrefixResolver,
    UuidPrefixGuardMiddleware,
)

from escalation import git_authority
from escalation import sweep as _sweep
from escalation.action_effects import effect_for
from escalation.authority import (
    PROMOTE_ALLOWED,
    PROMOTE_SENTINEL_BOUND_ROLES,
    ROLE_LEVEL_ALLOWLIST,
    l2_auto_close_class,
)
from escalation.canonical import canonical_root_cause
from escalation.categories import (
    EscalationCategory,
    UnregisteredEscalationCategory,
    require_registered_category,
)
from escalation.declared_pins import blocking_pin_declarations, format_refusal
from escalation.dedupe import DedupeConfig
from escalation.dedupe import submit_or_dedupe_off_loop as _dedupe_submit_or_dedupe_off_loop
from escalation.grant_delivery import GrantDelivery, grant_delivery_for, shortfall_reason
from escalation.guard_storm_alarm import GuardStormAlarm, file_storm_once
from escalation.merge_lane_resolution import (
    InvalidMergeLane,
    QueueAssignedLane,
    durable_relane_lane,
    resolve_merge_lane,
    validate_relane_target,
    validate_requested_lane,
)
from escalation.merge_status_answer import (
    LastOutcome,
    MergeStatusAnswer,
    MergeStatusSource,
    hint_for,
    map_terminal_state,
)
from escalation.mismatch_streak import DEFAULT_MISMATCH_STREAK_THRESHOLD, MismatchStreak
from escalation.models import (
    ACTION_KEEP_DRIVING,
    ACTION_TERMINATE_CLEANLY,
    AGENT_FILABLE_LEVELS,
    BORN_AT_L2_SEVERITIES,
    EVAL_LANE_CONTAINMENT_RESOLVER,
    HARNESS_SENTINEL_ROLE_PREFIXES,
    KNOWN_SEVERITIES,
    NOTE_TO_FILE_CLASS,
    PRE_SUBMIT_CHECK_RESOLVER,
    RESOLUTION_CLASSES,
    STATUS_ACCEPTED_UNPERSISTED,
    Escalation,
    EvidenceEntry,
    max_severity,
    note_to_file_class_conflict,
    recut_action_conflict,
)
from escalation.note_to_file import file_note_to_file, note_to_file_refusal
from escalation.pins import classify_pins
from escalation.policy_gate import identity_resolve_refusal, perform_claim, queue_kind_of
from escalation.project_root_guard import ProjectRootGuard
from escalation.queue import (
    AmendmentOutcome,
    EscalationQueue,
    ResolutionClassRequired,
    blank_resolve_outcome,
)
from escalation.queue import observed_submit_response as _observed_submit_response
from escalation.related_pending import related_pending
from escalation.server_instructions import ESCALATION_SERVER_INSTRUCTIONS
from escalation.sha_citations import resolve_cited_shas
from escalation.store_identity import StoreIdentity
from escalation.tool_description_block import AppendToEveryToolDescription

if TYPE_CHECKING:
    from orchestrator.merge_lane.queue_store import (
        MergeQueueStore,
        PersistedMergeRequest,
    )
    from orchestrator.merge_lane.types import LaneMetadataWrite

logger = logging.getLogger(__name__)

# Maximum number of seconds the server will block waiting for a merge outcome.
# Callers may pass a larger wait_secs value; the server silently clamps it to
# this limit so MCP framework timeouts (≈120 s) are never breached.
# Tests monkeypatch this constant to a tiny value (e.g. 0.1) to exercise the
# clamp+timeout branch in milliseconds.
_MAX_WAIT_SECS: int | float = 100


def _is_harness_sentinel_role(agent_role: str) -> bool:
    """Return True if *agent_role* belongs to the harness sentinel namespace.

    Defensively coerces *agent_role* via ``(agent_role or '')`` so that
    ``None`` or empty strings (possible on legacy/deserialized records) fall
    through to the downgrade path instead of raising ``AttributeError``.
    """
    return (agent_role or '').startswith(HARNESS_SENTINEL_ROLE_PREFIXES)


def _read_members(queue: EscalationQueue, member_ids: list[str]) -> dict[str, Escalation | None]:
    """Read each DISTINCT member id once — ``None`` for an id that does not resolve.

    The one member read ``promote_to_l2`` makes; :func:`_derive_l2_severity`,
    :func:`_sentinel_bound_task_ids` and :func:`_eval_lane_members` all consume it.  Through
    ``queue.get()`` rather than the queue root directly, so a member already
    resolved and archived between the watcher's drain and its promote still
    contributes (``get`` falls back to the archive), and repeated lookups of a
    genuinely nonexistent id are negative-cached rather than re-scanning the
    archive each time.
    """
    return {mid: queue.get(mid) for mid in dict.fromkeys(member_ids)}


def _partition_usable_members(
    members: dict[str, Escalation | None],
) -> tuple[dict[str, str], list[str]]:
    """Split *members* into ``({id: severity} usable, [id] unusable)``.

    USABLE means the id resolves AND its severity is in ``KNOWN_SEVERITIES``;
    :func:`_derive_l2_severity` says why.  The one home of that rule for both
    the derivation and :func:`_info_only_refusal`.
    """
    usable: dict[str, str] = {}
    unusable: list[str] = []
    for mid, member in members.items():
        if member is not None and member.severity in KNOWN_SEVERITIES:
            usable[mid] = member.severity
        else:
            unusable.append(mid)
    return usable, unusable


def _derive_l2_severity(members: dict[str, Escalation | None]) -> str | None:
    """Return max(member severities) for a promoted L2, or None if none is usable.

    This is what an OMITTED ``promote_to_l2(severity=...)`` argument resolves
    to (task 3976).  The old literal ``'blocking'`` default inflated every
    cluster of purely-informational L1s into a human-paging L2 — and did so
    non-deterministically, since the outcome hinged on whether the LLM caller
    happened to type the argument at all.

    *members* is :func:`_read_members`' answer, so an archived member still
    contributes its true severity.

    **The fold ranges over ``KNOWN_SEVERITIES`` ONLY.**  A member is USABLE
    only if it resolves AND its ``severity`` is in the vocabulary.  Nothing
    validates a record's severity on write — ``Escalation`` is a plain
    dataclass and ``queue.submit``/``_rewrite`` are field-agnostic
    passthroughs — so a legacy, corrupt, or externally-written member can carry
    an out-of-vocabulary string (``''``, ``'warn'``).  ``max_severity`` ranks
    an unknown at 0, but its ``>=`` tie-break would let that string WIN over a
    genuine ``'info'`` sibling and be minted onto the L2 verbatim, reported
    back through the response ``severity`` key and missed by cockpit's
    ``severity_weights``.  Treating it as unusable keeps the tool's promise
    that a filed severity is always one of ``KNOWN_SEVERITIES``.

    **Returning None means "the members say nothing".**  The two call paths
    need different fail-safes, so this function reports the fact rather than
    picking one:

    - CREATE must choose a severity, so it fails safe UP to ``'blocking'`` —
      today's behaviour, unchanged.  Rejecting the promotion instead would
      silently drop a promotion the caller believed it had made, and quieting
      it to ``'info'`` would fail in the dangerous direction.  This matches
      ``escalation.pins`` link 2: an unknown severity fails safe to pinning,
      never to conversion.
    - UPDATE must NOT: the existing L2 already carries a severity derived from
      real members, so an underivable set has nothing to contribute.  Failing
      up there would inflate a correctly-inherited ``info`` L2 to ``blocking``
      (and bump ``updated_at``, re-triggering the watcher's re-assess) merely
      because an id was typo'd or momentarily unreadable.

    Either way the unusable ids are named at WARNING — loud, never silent.

    A PARTIALLY usable set derives from the usable subset only — discarding a
    known-info member because a sibling id was unreadable would reintroduce
    the very inflation this exists to remove.  The fold is therefore seeded
    from the first USABLE member rather than from ``'info'``: an empty-ish
    seed would be indistinguishable from a real info member, and the explicit
    nothing-usable branch is what carries the fail-safe.
    """
    usable, unusable = _partition_usable_members(members)
    for mid in unusable:
        member = members[mid]
        if member is not None:
            logger.warning(
                'promote_to_l2: member escalation %s carries out-of-vocabulary '
                'severity %r (expected one of %s); excluding it from the derived '
                'L2 severity rather than propagating it.',
                mid, member.severity, sorted(KNOWN_SEVERITIES),
            )
    resolved = list(usable.values())

    if not resolved:
        logger.warning(
            'promote_to_l2: no member escalation yielded a usable severity for %s '
            '— cannot derive an L2 severity from members. Unusable ids: %s',
            list(members), ', '.join(unusable) or '(none)',
        )
        return None

    if unusable:
        logger.warning(
            'promote_to_l2: %d of %d member escalation(s) yielded no usable '
            'severity; deriving from the usable subset only. Unusable ids: %s',
            len(unusable), len(members), ', '.join(unusable),
        )

    derived = resolved[0]
    for sev in resolved[1:]:
        derived = max_severity(derived, sev)
    return derived


def _info_only_refusal(members: dict[str, Escalation | None]) -> dict[str, Any]:
    """The ``info_only_cluster`` refusal for a cluster that derived ``'info'``.

    The refusal's ``members`` key names only the records the derivation used —
    each one ``'info'``, since they derived ``'info'`` — so each is safe to
    close at L1.  Every other id goes to ``unusable``: a phantom id has no
    record to close, and an out-of-vocabulary severity is not known to be
    informational.  The *members* argument is :func:`_read_members`' answer.
    """
    usable, unusable = _partition_usable_members(members)
    return {
        'status': 'refused',
        'code': 'info_only_cluster',
        'members': list(usable),
        'unusable': unusable,
        'derived_severity': 'info',
    }


def _claimed_members(
    queue: EscalationQueue, member_ids: list[str], *, fold_target: str | None,
) -> dict[str, list[str]]:
    """Map each of *member_ids* already in a pending L2 other than *fold_target* to those L2s.

    An L1 joins at most one pending L2 (task 3587). Resolution cascades only
    downward, so a second parent is left pending over dismissed members once
    the first closes. The fold target is not a co-parent of itself.
    """
    claimed: dict[str, list[str]] = {}
    for member_id, parents in queue.pending_l2_parents(member_ids).items():
        others = sorted(parent for parent in parents if parent != fold_target)
        if others:
            claimed[member_id] = others
    return claimed


def _already_clustered_refusal(claimed: dict[str, list[str]]) -> dict[str, Any]:
    """The ``members_already_clustered`` refusal: every member already has a pending L2."""
    return {
        'status': 'refused',
        'code': 'members_already_clustered',
        'claimed': claimed,
        'next_action': 'amend or fold into the named parent instead',
    }


def _park_on_info_refusal(rec: Escalation) -> dict[str, Any] | None:
    """The ``park_on_info`` refusal for parking a never-pinning *rec*, else None.

    Whether *rec* pins is the pin chain's answer
    (``escalation/src/escalation/pins.py::classify_pins``), whose non-pinning
    class is the info record (link 1). A park could not hold that record's task
    (task 6578). The chain is asked with no live claimant, because the park's
    teardown kills the run before the stranded-blocked sweep looks.
    """
    if not classify_pins(rec.task_id, [rec], live_claimant=False).non_pinning:
        return None
    return {
        'error': (
            f'refusing to park info-severity escalation {rec.id} (task '
            f'{rec.task_id}): an info record never pins its task (pins.py '
            'link 1), so the park could not hold it and the stranded-blocked '
            'sweep would re-pend it'
        ),
        'code': 'park_on_info',
        'hint': (
            f'to hold task {rec.task_id}, defer it on fused-memory: '
            f"set_task_status(id='{rec.task_id}', status='deferred', "
            f"deferral={{'kind': 'until_condition', 'condition': 'Leo rules "
            f"{rec.id}', 'reason': '<one line>'}}) -- see "
            'docs/task-authoring.md §9 "Deferring a task". Otherwise leave '
            f"{rec.id} pending, or close it with action='close_only'."
        ),
        'escalation_id': rec.id,
        'task_id': rec.task_id,
    }


def _sentinel_bound_task_ids(members: dict[str, Escalation | None]) -> frozenset[str]:
    """Return the task ids a promote of *members* must be minted under, or empty if unconstrained.

    Non-empty only when at least one member resolves AND every RESOLVED
    member was filed under a role in ``authority.PROMOTE_SENTINEL_BOUND_ROLES``;
    the result is then those members' own (sentinel) task ids.  A mixed
    cluster is unconstrained: an ordinary member already pins its real task,
    so a real-id filing deepens nothing.  Unresolvable ids are ignored, the
    fail-open direction — an unreadable id proves nothing and must never
    block a human-escalation path.  *members* is :func:`_read_members`' answer.
    """
    bound_task_ids: set[str] = set()
    for member in members.values():
        if member is None:
            continue
        if member.agent_role not in PROMOTE_SENTINEL_BOUND_ROLES:
            return frozenset()
        bound_task_ids.add(member.task_id)
    return frozenset(bound_task_ids)


def _eval_lane_members(members: dict[str, Escalation | None]) -> dict[str, str]:
    """Map each resolvable member that carries eval-lane provenance to its reason.

    Judged from the member's OWN record (task id and worktree), so a cluster
    promoted under a production task id still cannot carry an eval-lane record
    into a human L2.  *members* is :func:`_read_members`' answer.
    """
    flagged: dict[str, str] = {}
    for member_id, member in members.items():
        if member is None:
            continue
        reason = eval_lane_provenance(member.task_id, member.worktree)
        if reason is not None:
            flagged[member_id] = reason
    return flagged


def _eval_lane_refusal(subject: str) -> dict[str, str]:
    """The ``promote_to_l2`` refusal for an eval-lane *subject*; nothing is minted."""
    return {
        'error': (
            f'{subject}; eval-lane escalations are contained to the eval harness '
            'and never promoted to the human L2 queue. Close the eval-lane L1(s) '
            "with resolve_issue(action='close_only', resolution_class='benign') "
            'and re-promote only the production members, if any, under a '
            'production task_id.'
        ),
        'code': 'eval_lane_contained',
    }


def _amend_not_pending_refusal(escalation_id: str, status: str) -> dict[str, str]:
    """The ``amend_escalation`` refusal for a record that exists but is *status*."""
    return {
        'error': (
            f'Escalation {escalation_id} is {status}, not pending; only a pending '
            'record can be amended. Nothing was recorded.'
        ),
        'code': 'not_pending',
        'status': status,
    }


# The role the steward's own filings carry (orchestrator.steward
# _auto_escalate_to_human files under orchestrator.agents.roles.STEWARD.name,
# which escalation cannot import). Level-1 is the
# steward's documented recourse, so an L1 from this role — or from a harness
# sentinel — is the EXPECTED shape and is not logged.
_EXPECTED_L1_FILER_ROLE = 'steward'


def _warn_if_unexpected_l1_filer(agent_role: str, task_id: str, category: str) -> None:
    """Log a WARNING when a non-steward, non-sentinel role files at ``level=1``.

    Task 3236 amendment.  ``level=1`` is deliberately NOT role-gated, and that
    is a considered choice rather than an oversight:

    - ``agent_role`` is a free-form MCP tool argument, not an enforced
      property.  A hard gate on ``agent_role == 'steward'`` is defeated by any
      caller that simply passes that string, so it would buy the APPEARANCE of
      authority enforcement without the substance.
    - Worse, a hard REJECT is not fail-safe.  The steward briefing does not
      mandate any particular ``agent_role`` spelling, so a steward filing under
      a different string would have its re-escalation rejected and lost —
      re-introducing precisely the swallowed-re-escalation failure this task
      exists to fix.  The C4/D3 severity precedent is a DOWNGRADE (the record
      still lands), never a rejection.

    So the level axis is closed by OBSERVABILITY instead of by a gate: every
    unexpected L1 filing is loud and attributable in the server log, honouring
    the loud-over-silent-degradation norm.  ``_ESCALATION_INSTRUCTIONS`` in
    ``orchestrator.agents.roles`` states the same thing to agents.
    """
    role = agent_role or ''
    if role == _EXPECTED_L1_FILER_ROLE or _is_harness_sentinel_role(role):
        return
    logger.warning(
        'Level-1 escalation filed by agent_role=%r (task_id=%r, category=%r), '
        'which is neither %r nor a harness sentinel. Level 1 skips the steward, '
        'is read by escalation-watcher-auto (which may promote to L2), and pins '
        'the task via QUEUE_HANDOFF independently of the filer. This is allowed '
        'but recorded: agent_role is caller-supplied, so it is observed, not '
        'enforced.',
        role, task_id, category, _EXPECTED_L1_FILER_ROLE,
    )


# ---------------------------------------------------------------------------
# Connection-capability header names — resolve_issue enforcement
# (escalation-connection-capability-guard-prd.md, task alpha).
# ---------------------------------------------------------------------------
# No pre-existing house header convention was found in this codebase (a grep
# turned up only mcp-session-id / content-type in HTTP tests), so these adopt
# the PRD's proposed names. get_http_headers() lowercases every header key,
# so these constants are lowercase; HTTP header names are themselves
# case-insensitive on the wire, so a client may send any letter-casing.
_LEVELS_HEADER = 'x-escalation-levels'
_IDENTITY_HEADER = 'x-escalation-identity'


def _parse_levels(raw: str) -> set[int]:
    """Parse a comma-separated X-Escalation-Levels header value into a set of ints.

    Whitespace around each token is tolerated (e.g. ``"0, 1"``). Raises
    ``ValueError`` — fail-closed — when the header is empty/whitespace-only,
    any token is empty (e.g. ``"0,,1"``), or any token is not a non-negative
    integer (rejects negatives like ``"-1"`` and floats like ``"1.0"``), so a
    malformed restriction is never silently treated as "no restriction".
    """
    tokens = [t.strip() for t in raw.split(',')]
    if not tokens or any(not t or not t.isdigit() for t in tokens):
        raise ValueError(f'invalid X-Escalation-Levels value: {raw!r}')
    return {int(t) for t in tokens}


def _get_merge_worker(harness: Any | None) -> Any | None:
    """Return the live merge worker from *harness*, or None if not available.

    Centralises the ``getattr(harness, '_merge_worker', None)`` probe so that
    the private attribute name lives in exactly one place.  When *harness* is
    None (standalone mode / unit tests that wire no harness) returns None.
    Returns None — rather than raising — when the attribute is absent, so a
    future rename degrades gracefully rather than crashing; callers should warn
    if the worker is unexpectedly None.

    The ideal long-term fix is a public ``harness.merge_worker_snapshot()``
    accessor that removes the duck-typed coupling entirely; that requires a
    harness module change scoped to a separate task.
    """
    if harness is None:
        return None
    return getattr(harness, '_merge_worker', None)


def _get_terminal_retention(harness: Any | None) -> Any | None:
    """Return the harness-mounted TerminalOutcomeRetention ring, or None.

    Centralises the ``getattr(harness, '_terminal_retention', None)`` probe so
    the private attribute name lives in exactly one place.  No read side
    remains: merge_status no longer consults the ring.  Its only users are
    merge_request's writes (dispatch outcomes and coalesce aliases) and
    merge_cancel's ``retire_cancelled_merge_request``.
    Returns None — rather than raising — when *harness* is None (standalone
    mode / unit tests that wire no harness) or the attribute is absent, so a
    future rename degrades gracefully.

    No production code path currently constructs a TerminalOutcomeRetention
    and assigns it to ``harness._terminal_retention`` (task 3149 tracks
    deciding whether to wire it or delete the ring); until then this always
    resolves to None outside tests, and every call site keeps behaving
    exactly as it did before this accessor existed.
    """
    if harness is None:
        return None
    return getattr(harness, '_terminal_retention', None)


def _granted_files_blocker(harness: Any | None, task_id: str) -> GrantDelivery | None:
    """Ask *harness* why a scope grant for *task_id* could not land; never raises.

    Centralises the ``granted_files_delivery_blocker`` probe
    (``orchestrator/src/orchestrator/harness.py::Harness.granted_files_delivery_blocker``)
    so its name lives in exactly one place.  When *harness* is None nothing
    routes the grant, so the answer is ``NO_ORCHESTRATOR``.  An absent or
    failing probe answers None: routing in ``Harness._on_escalation_resolved``
    does not depend on it, so the grant is still scheduled, and a diagnostic
    must never fail a resolution — the same best-effort contract as the
    ``escalate_model`` routing-tier bump.
    """
    if harness is None:
        return GrantDelivery.NO_ORCHESTRATOR
    probe = getattr(harness, 'granted_files_delivery_blocker', None)
    if not callable(probe):
        return None
    try:
        blocker = probe(task_id)
    except Exception:
        logger.warning(
            'granted_files delivery probe failed for task %s (non-fatal)',
            task_id, exc_info=True,
        )
        return None
    if blocker is None or isinstance(blocker, GrantDelivery):
        return blocker
    logger.warning(
        'granted_files delivery probe for task %s answered %r, not a '
        'GrantDelivery (ignored)', task_id, blocker,
    )
    return None


def _stamp_grant_delivery(
    payload: dict[str, Any],
    *,
    harness: Any | None,
    task_id: str,
    granted_files: list[str] | None,
    workflow_disposition: str,
    applied: bool,
) -> dict[str, Any]:
    """Add ``granted_files_delivery`` (always) and its reason (on a shortfall) to *payload*."""
    delivery = grant_delivery_for(
        granted_files=granted_files,
        workflow_disposition=workflow_disposition,
        applied=applied,
        probe_blocker=lambda: _granted_files_blocker(harness, task_id),
    )
    payload['granted_files_delivery'] = delivery.value
    reason = shortfall_reason(
        delivery, task_id=task_id, granted_files=granted_files or [],
    )
    if reason is not None:
        payload['granted_files_delivery_reason'] = reason
    return payload


def _get_merge_journal(harness: Any | None) -> MergeQueueStore | None:
    """Return the harness-mounted durable merge journal, or None.

    The journal tier reads the SAME ``MergeQueueStore`` instance the merge
    worker records to and ``recover_pending_merges`` reads, so ``load()`` is a
    scan of its in-memory mirror: no file I/O on the event loop (INV-8).  The
    runtime-only import and the isinstance check validate the duck-typed
    private-attribute probe at this boundary, the ``_get_merge_worker``
    convention plus a type.
    """
    if harness is None:
        return None
    try:
        from orchestrator.merge_lane.queue_store import (
            MergeQueueStore,
        )
    except ImportError:
        return None
    store = getattr(harness, '_merge_store', None)
    return store if isinstance(store, MergeQueueStore) else None


@dataclass(frozen=True)
class _PollKey:
    """One merge_status lookup: request_id outranks branch, which outranks task_id.

    ``branch`` holds the bare id every producer writes (``QueuedBranch.bare_id``),
    so a key carrying a branch is built through :meth:`parse`.
    """

    request_id: str | None = None
    branch: str | None = None
    task_id: str | None = None

    @classmethod
    def parse(
        cls,
        *,
        request_id: str | None,
        branch: str | None,
        task_id: str | None,
        branch_prefix: str,
    ) -> _PollKey:
        bare = bare_queued_branch_id(branch, branch_prefix) if branch is not None else None
        return cls(request_id=request_id, branch=bare, task_id=task_id)

    @property
    def landing_key(self) -> str | None:
        return self.branch if self.branch is not None else self.task_id

    def matches(self, request_id: str | None, branch: str | None, task_id: str | None) -> bool:
        if self.request_id is not None:
            return request_id == self.request_id
        return (self.branch is not None and branch == self.branch) or (
            self.task_id is not None and task_id == self.task_id
        )


@dataclass(frozen=True)
class _DurableHistory:
    """The newest durable finalize row for a key, and the stale_record reason it implies."""

    row: dict[str, Any]
    reason: MergeReason


class _ProbeFailed(Exception):
    """A merge_status tier's probe raised: the walk ends as unknown/probe_failed."""

    def __init__(self, source: MergeStatusSource) -> None:
        super().__init__(source.value)
        self.source = source

    def answer_for(self, key: _PollKey) -> MergeStatusAnswer:
        return MergeStatusAnswer.epistemic(
            MergeState.unknown, MergeReason.probe_failed, key.request_id, source=self.source,
        )


@dataclass(frozen=True)
class _HistoryRead:
    """merge_status's one up-front cross-run read: the newest durable row, or that it failed."""

    history: _DurableHistory | None
    failed: bool

    def __post_init__(self) -> None:
        if self.failed and self.history is not None:
            raise ValueError('_HistoryRead: a failed read carries no history row')

    @classmethod
    def found(cls, history: _DurableHistory | None) -> _HistoryRead:
        return cls(history, failed=False)

    @classmethod
    def failure(cls) -> _HistoryRead:
        return cls(None, failed=True)

    def history_or_probe_failure(self) -> _DurableHistory | None:
        """The cross-run tier's own answer: a failed read ends the walk at this tier."""
        if self.failed:
            raise _ProbeFailed(MergeStatusSource.event_store_cross_run)
        return self.history

    def last_outcome(self) -> LastOutcome | None:
        return LastOutcome.from_row(self.history.row) if self.history is not None else None


def _require_matching_project_root(wired_root: Path, project_root: str) -> str | None:
    """Return an error message if *project_root* doesn't match *wired_root*.

    The escalation server closes over exactly one project, so *project_root*
    can never be used to route a call — it is a defensive validation guard.
    Resolved-path equality (not string equality) so trailing slashes /
    relative segments / symlink differences don't produce false-positive
    mismatches.  Returns None when they match.

    Shared by claim_warm_worktree and release_warm_worktree (PRD β, task
    2011), which pass their harness's git_ops root, and by
    ``_project_root_refusal``, which passes the store identity's root, so a
    caller that mis-targets an escalation MCP endpoint gets one clean,
    testable failure wording.
    """
    wired_resolved = wired_root.resolve()
    given_root = Path(project_root).resolve()
    if given_root != wired_resolved:
        return (
            f'project_root mismatch: {project_root!r} does not match this '
            f"server's wired project ({wired_root!s}, "
            f'resolved {wired_resolved!s}).'
        )
    return None


def _project_root_refusal(identity: StoreIdentity, project_root: str) -> str | None:
    """The PRD §6.3 verdict on an asserted *project_root*: a refusal message, or None to proceed.

    ``create_server`` hands it to ``escalation.project_root_guard::ProjectRootGuard``.
    """
    if identity.kind == 'reconciliation':
        return (
            f'this endpoint serves the reconciliation store ({identity.queue_dir}), '
            'not a project task queue; it never contains orchestrator task escalations '
            f'(asserted project_root={project_root!r}).'
        )
    assert identity.project_root is not None
    mismatch = _require_matching_project_root(identity.project_root, project_root)
    if mismatch is None:
        return None
    return (
        f'{mismatch} This endpoint serves project {identity.project_id!r} '
        f'(escalation store {identity.queue_dir}).'
    )


def _project_task_runtime_entry(s: Any) -> TaskRuntimeEntry:
    """Project one duck-typed ``TaskRuntimeState``-shaped object into the
    wire-checked ``TaskRuntimeEntry`` (used by ``get_task_runtime_state``).

    ``phase``/``lane_state`` are machine-checked ``Literal`` vocabularies on
    the wire (INV-1) but free-form ``str`` on the orchestrator source
    (``orchestrator.task_runtime.TaskRuntimeState``, produced by that
    module's ``_derive_phase``/``_LANE_STATE_MAP``). Both currently only
    ever emit values inside today's vocab, but that is a cross-package
    coupling, not an enforced invariant: if a future orchestrator change
    ever emits a value outside it, this degrades ONLY that one task to an
    honest per-task error entry (loud, but isolated) rather than letting a
    single bad task's ``ValidationError`` take down the entire snapshot —
    every other task must still render on the dashboard.
    ``TaskRuntimeEntry.model_construct`` (bypasses validation) is used for
    the fallback so a pathological double-fault (e.g. ``task_id`` itself
    also being malformed) still cannot raise.
    """
    try:
        return TaskRuntimeEntry(
            task_id=s.task_id,
            has_worktree=s.has_worktree,
            loops=s.loops,
            attempts=s.attempts,
            started=s.started,
            lane=s.lane,
            phase=s.phase,
            lane_state=s.lane_state,
            error=getattr(s, 'error', None),
        )
    except ValidationError as exc:
        logger.warning(
            'get_task_runtime_state: task %r failed wire-contract validation, '
            'degrading to an honest error entry: %s',
            getattr(s, 'task_id', '<unknown>'), exc,
        )
        return TaskRuntimeEntry.model_construct(
            task_id=s.task_id,
            has_worktree=s.has_worktree,
            loops=None,
            attempts=None,
            started=None,
            lane=None,
            phase=None,
            lane_state=None,
            error=f'wire-contract violation: {exc}'[:200],
        )


# C1 action enum for resolve_issue — five valid values, two disposition buckets.
RESOLVE_ACTIONS: tuple[str, ...] = ('resume', 'restart', 'park', 'abandon', 'close_only')
# park is no longer dismissed — it keeps the record open at L2 (version-a).
_DISMISS_ACTIONS: frozenset[str] = frozenset({'abandon', 'close_only'})

# OUTPUT keys of a compact row — the triage-relevant subset a long-running L2
# watcher needs to decide whether to pull a full record.  NOTE these are output
# keys, not model field names: ``member_ids`` is a PROJECTION of the model's
# ``members`` list (renamed once, in _compact_escalation below), so this tuple is
# no longer a pure key subset of Escalation.to_dict().
# The heavy fields (detail, options, train_state, workflow_state, worktree,
# dedupe_*) are still dropped to keep the watcher's context small as the pending
# pile grows during an AFK window; `detail` in particular is the unbounded
# free-text field that motivated compact mode.  ``root_cause`` and
# ``member_ids`` are what let a rotating watcher rebuild `already_promoted` from
# the drain ALONE, with no session memory (task 3997, C1).  ``amendments`` is
# deliberately NOT projected, so preserved incoming framing never inflates a
# drain.
#
# NEITHER OF THE TWO ADDED FIELDS IS BOUNDED IN PRINCIPLE, and this comment used
# to claim they were "bounded by construction" — they are not.  ``promote_to_l2``
# validates only that ``root_cause`` is non-empty and canonicalises to something,
# so an arbitrarily long key rides every compact row, and ``member_ids`` grows
# with cluster size.  Both are short in PRACTICE (a one-line dedup key; ~20-char
# ids), which is the actual basis for including them.  Bounding them here was
# considered and REJECTED in both available forms: truncating ``root_cause`` in
# the projection would silently break the C1 rebuild that is its entire point
# (the key would no longer canonicalise to what the server matches on), and
# capping it at mint would either fail a legitimate promote outright or collapse
# two distinct keys into one L2 — over-folding, the very failure the amendment
# storm report exists to surface.  The cost is real and named rather than
# denied: every compact reader pays it, including the dashboard's
# ``fetch_pins_recovery`` poll (dashboard/.../escalations.py), which asks for
# ``compact=True`` on a loop and reads nothing but ``pins_recovery``.
#
# NO CANONICAL-FORM FIELD IS PROJECTED (task 3998), deliberately: matching moved
# to the canonical form, but adding a second key would roughly double
# root_cause's share of every compact row for no gain.  A client-side rebuild
# should import ``escalation.canonical.canonical_root_cause`` — it is exported
# publicly for exactly that — rather than reimplementing the transform; and
# because the server now folds near-duplicates itself, a rebuild sees ONE row
# where it used to see two.  A rebuild that compares raw strings creates no
# duplicate L2 (it re-promotes a near-duplicate, the server folds it and answers
# ``status:'updated'``), but a fold is "no duplicate created", NOT "nothing
# happened": ``EscalationQueue.add_members_to_l2`` records the new spelling as an
# amendment and a ``root_cause_variants`` entry and bumps ``updated_at``, so any
# triage-ack on that L2 goes stale (updated_at > triaged_at) and is re-triaged
# under the stamp-then-skip protocol, and each new spelling advances the count
# against ``_ROOT_CAUSE_OVERFOLD_VARIANT_THRESHOLD``, which can trigger
# ``_report_root_cause_overfold``.  Canonical comparison is therefore the
# EXPECTED client behaviour, not an optional refinement.
#
# The triage-ack fields (triaged_at, triaged_by, triage_note, updated_at) are
# included so a compact drain can decide stamp-then-skip without a per-record
# get_escalation round-trip.
_COMPACT_ESCALATION_FIELDS = (
    'id', 'task_id', 'category', 'severity', 'level', 'status',
    'summary', 'suggested_action', 'timestamp',
    'triaged_at', 'triaged_by', 'triage_note', 'updated_at',
    'root_cause', 'member_ids',
    # pin_declared_by (task 4377) — the declared-dependency marker.
    #
    # WHY IT IS PROJECTED: a bulk closer that drains COMPACT rows must be able
    # to tell a declared pin from an ordinary homogeneous cluster member BEFORE
    # it acts.  On 2026-08-08 all eleven members of esc-3237-5 were
    # indistinguishable by id, level, category, severity, agent_role and
    # summary, and the sole marker on esc-3371-2 lived in prose nothing linked
    # from; the cascade close spent it and mu-gate specimen task 3371 is gone.
    # Same class of finding as task 3997's dedup-critical fields.
    #
    # ITS COST, named: it rides EVERY compact row as `[]` for the overwhelming
    # majority of records (~22 bytes), including the dashboard's
    # fetch_pins_recovery poll.  In practice the populated form is short too — a
    # handful of short declarer strings — which is the actual basis for
    # including it rather than an assertion that it is free.
    #
    # WHY pin_declared_reason IS NOT PROJECTED: unbounded free text, the same
    # property that keeps `detail` out.  The projected declarer list is the
    # signal to pull the full record via get_escalation.
    #
    # WHY IT IS ALWAYS PROJECTED, never conditionally omitted: `pins_recovery`
    # already gives ABSENCE a specific meaning here ("could not be computed"),
    # and giving absence a second, different meaning on a neighbouring key would
    # be exactly the legibility trap that contract exists to prevent.
    'pin_declared_by',
    # The executor's precheck and the coordinator's apply read the claim from a compact drain.
    'policy_class', 'claimed_at', 'claimed_by',
    # project_id (task 4951) is DELIBERATELY NOT PROJECTED — decided in task 5776
    # (won't-fix), so do not re-file it as an oversight.
    #
    # THE GAP IS REAL BUT NARROW: the reconciliation queue is shared across
    # projects, so a compact row there cannot name its subject project.  An
    # orchestrator queue is per-project (each endpoint serves one project), so
    # for those the answer is already the endpoint itself.
    #
    # WHY IT IS NOT WORTH A KEY ON EVERY ROW: (1) the in-repo consumers
    # (orphaned_recon_escalation_sweep.py::escalation_project_id and
    # derive_orphaned_recon_escalations.py) read FULL records, so nothing needs
    # it; (2) `None` means UNSTAMPED, and `attach_dedupe_child` never backfills a
    # folded parent, so a parent filed before 4951 never gains it — a compact
    # reader would see `null`, could not tell "legacy" from "no project", and
    # would STILL need a get_escalation round-trip for exactly the records it
    # cares about; (3) it costs ~20 bytes (`"project_id":null`) on
    # EVERY compact row, including the dashboard's fetch_pins_recovery poll that
    # reads nothing but `pins_recovery`, for a value that is null on the
    # overwhelming majority.
    #
    # IF A PROJECT-SCOPED COMPACT DRAIN EVER EXISTS: add a server-side
    # `project_id` filter to get_pending_escalations (one filtered value per
    # call, no per-row cost) rather than widening this tuple — and note that no
    # such filter exists today.
)

# get_pending_escalations(compact=True) additionally keeps its computed
# pins_recovery annotation: the dashboard reads compact records, so dropping it
# here would blank the whole PINNING surface.  Kept as a separate tuple so
# get_task_escalations — which never computes the annotation — is untouched.
_COMPACT_PENDING_FIELDS = (*_COMPACT_ESCALATION_FIELDS, 'pins_recovery')


def _compact_escalation(d: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """Project one Escalation.to_dict() into a compact row over *fields*.

    THE single site that knows compact rows expose ``member_ids`` where the model
    says ``members`` (task 3997).  Both compact apply sites route through here so
    the rename exists exactly once; widening _COMPACT_ESCALATION_FIELDS is then
    enough to change both tools' wire shape.

    Keys absent from *d* are OMITTED rather than defaulted.  That is not
    defensive tidiness: ``pins_recovery`` is deliberately absent when it cannot
    be computed, and emitting a false ``[]`` there reads as "nothing pins this
    task" — the exact collapse (esc-3163) the omission contract exists to
    prevent.
    """
    row: dict[str, Any] = {}
    for k in fields:
        if k == 'member_ids':
            # Projection, not a model field: renamed from `members`.  Copied so a
            # caller mutating the row cannot reach back into the loaded record.
            row[k] = list(d.get('members', []))
        elif k in d:
            row[k] = d[k]
    return row


# INV-4 storm escape for L2 amendment truncation (task 3997).  Sizing: with
# ``escalation/src/escalation/amendments.py::MAX_AMENDMENTS`` = 20, ONE L2 has to fold
# 21+ times inside the window to truncate even ONCE, so three truncations in an
# hour is not routine churn.
# It says either the cap is systematically wrong for the live fold rate, or
# root-cause matching is over-folding unrelated clusters into a single L2 — and
# task 3998 canonicalises that matching, which RAISES the fold rate BY DESIGN.
# Both readings are worth a human-adjacent signal rather than a WARNING nobody
# reads; the durable per-record ``amendments_truncated`` counter remains the
# primary structured fact (INV-8), this is the notification layered on it.
#
# Module constants rather than a config leaf, following the sanctioned
# precedent of ``reconciliation/harness.py``'s ``_PLACEHOLDER_DROP_STORM_*``,
# whose stated reason — the counter is private to this module — holds
# identically here.  They are still passed per ``record()`` call because that
# is ``StormCounter``'s API (see its RELOAD SAFETY note).
_AMENDMENT_TRUNCATION_STORM_THRESHOLD = 3
_AMENDMENT_TRUNCATION_STORM_WINDOW_SECONDS = 3600.0  # 1 h

# A stable SYNTHETIC anchor (not a real task id), mirroring
# ``markup_tripwire._ANCHOR_TASK_ID`` and its siblings.  The condition this
# report describes — cap sizing, or root-cause matching over-folding unrelated
# clusters — is SYSTEM-scoped, and a burst routinely spans several L2s across
# several tasks, so filing it against whichever promote happened to cross the
# threshold would be arbitrary attribution with two real costs:
# ``get_task_escalations(that_task)`` would surface an infra record unrelated to
# the task, and because this helper calls ``_submit_or_dedupe`` directly (it
# must never fail the promote) it bypasses the terminal-task chokepoint, so the
# report could land PENDING on an already-terminal task.
# The affected L2 ids stay named in the summary and detail, which is where the
# attribution belongs.  The ids also form one greppable
# ``esc-l2-amendment-truncation-N`` series.
_AMENDMENT_TRUNCATION_ANCHOR_TASK_ID = 'l2-amendment-truncation'


# --- Leaked-envelope-markup residue anchors (task 3690, PRD section 4 C2) ---
#
# Two SYNTHETIC anchors, same reasoning as ``_AMENDMENT_TRUNCATION_ANCHOR_TASK_ID``
# above and as ``markup_tripwire._ANCHOR_TASK_ID``: both conditions are properties
# of the HARNESS serialization leak, not of whichever task's call happened to
# carry the damage.  The middleware's residue record has no ``task_id`` at all —
# it resolves ``agent_id``/``project`` and deliberately does not guess a task —
# so there is no caller task to file against even if one were wanted.
#
# They are DISTINCT anchors because the two records have opposite dedup needs.
# Each residue record holds a different caller's payload, so folding two would
# destroy one and every one must land on its own; a storm record is a rate alarm about a
# condition, so a second one while the first is still open is noise.  One shared
# anchor would force a single answer to both.
_MARKUP_RESIDUE_ANCHOR_TASK_ID = 'mcp-markup-residue'
_MARKUP_STORM_ANCHOR_TASK_ID = 'mcp-markup-storm'

# The sentinel role these records are filed under.  A born-at-L2 record must
# carry a role in ``escalation/models.py::HARNESS_SENTINEL_ROLE_PREFIXES`` — the same contract
# ``submit.py`` enforces at its argument boundary for the file-backed CLI, and
# the reason the agent-role downgrade gate below exists.  The residue sink
# writes ``level=2`` directly via ``queue.submit`` and so bypasses that gate;
# honouring the contract here is what keeps the on-disk record legal rather than
# merely unchecked.
_MARKUP_GUARD_AGENT_ROLE = 'harness-markup-guard'

_MARKUP_STORM_ALARM = GuardStormAlarm(
    anchor_task_id=_MARKUP_STORM_ANCHOR_TASK_ID,
    category=EscalationCategory.MCP_MARKUP_STORM,
    agent_role=_MARKUP_GUARD_AGENT_ROLE,
    condition='the serialization leak is ACTIVE',
    suggested_action=(
        'identify the leaking caller from the markup_detected facts, then '
        f'{MARKUP_RECURRENCE_ROUTING}'
    ),
)

# Born-at-L2 severity for the residue record.  ``level=2`` and a severity in
# ``BORN_AT_L2_SEVERITIES`` are one decision, not two: ``models`` states that an
# escalation is born at L2 *when* its severity is in that set, so a level=2
# record carrying 'info' would be internally incoherent to every reader of the
# consumer-per-level contract.
#
# THE SIBLING GUARDS FILE THE SAME RECORD CLASS AT 'blocking'
# (``orchestrator.mcp.markup_sink.file_residue``), and that is ONE rule
# resolving two ways, not two sites disagreeing.  The rule is the sentinel-role
# gate directly below — ``_is_harness_sentinel_role`` — which this repo applies
# wherever a born-at-L2 severity is minted: ``_chokepoint_or_submit`` downgrades
# critical/urgent to 'blocking' for any non-sentinel role, and ``submit.py``
# rejects a non-sentinel ``--agent-role`` outright.  This guard runs INSIDE the
# escalation server and files as ``harness-markup-guard``, a sentinel; the
# orchestrator-side guards file as ``plan-tools-markup-guard`` /
# ``verdict-tools-markup-guard``, which are not, so 'blocking' is the only
# severity those records may legally carry.  Both sites reach the queue through
# a direct ``queue.submit`` that bypasses the gate, so each honours the rule by
# construction rather than by being checked — which is exactly why the answer is
# written down at both, and why neither may be "made to match" the other by
# changing the severity alone.
#
# The severity is NOT the flood control, and must not be mistaken for it: an
# actively running leak files one undeduped level=2 record per refused call, and
# ``escalation.watcher`` emits one notification per pending L2 (it exits after
# the first match and re-arms), so N refusals page N times regardless of which
# born-at-L2 severity is written.  Batching that channel is the L2 watcher's own
# concern — see the digest rule in ``skills/escalation-watcher/SKILL.md`` and the
# rolling-window ceiling ``scripts/dashboard-watchdog.py`` already keeps — and
# filed as follow-up work rather than fixed here, because the alternative inside
# this sink is to dedup residue records, which destroys the one payload each of
# them exists to preserve.
_MARKUP_RESIDUE_SEVERITY = 'critical'

# The uuid-prefix guard's forward_on_ambiguity declaration: PRD C3 rules that
# every tool on this server forwards, and the registration test pins this set
# to the live list_tools().
_ESCALATION_SERVER_TOOL_NAMES: frozenset[str] = frozenset({
    'amend_escalation',
    'claim_policy_class',
    'claim_warm_worktree',
    'clear_verify_host_quarantine',
    'declare_pin',
    'escalate_blocker',
    'escalate_info',
    'get_escalation',
    'get_merge_halt_status',
    'get_merge_queue',
    'get_pending_escalations',
    'get_task_escalation_history',
    'get_task_escalations',
    'get_task_runtime_state',
    'halt_merge_queue',
    'halt_scheduler',
    'merge_cancel',
    'merge_relane',
    'merge_request',
    'merge_status',
    'promote_to_l2',
    'release_warm_worktree',
    'release_workflow',
    'reload_config',
    'resolve_escalation_shas',
    'resolve_issue',
    'resume_scheduler',
    'stamp_triage',
    'unhalt_merge_queue',
})

# The uuid-prefix guard's burst alarm: a synthetic anchor for the same reason as
# the markup storm's, and its own category and sentinel role, because dedup and
# the L2 watcher both tell the two alarms apart by them.
_UUID_PREFIX_STORM_ANCHOR_TASK_ID = 'uuid-prefix-storm'
_UUID_PREFIX_GUARD_AGENT_ROLE = 'harness-uuid-prefix-guard'
_UUID_PREFIX_STORM_ALARM = GuardStormAlarm(
    anchor_task_id=_UUID_PREFIX_STORM_ANCHOR_TASK_ID,
    category=EscalationCategory.UUID_PREFIX_STORM,
    agent_role=_UUID_PREFIX_GUARD_AGENT_ROLE,
    condition='truncated-uuid citations are being forwarded unresolved',
    suggested_action=(
        'read the uuid_prefix_detected facts. resolver_unavailable carries a reason: '
        'timed_out means fused-memory POST /resolve-prefix gave no answer within the '
        'client deadline, usually load; a sustained burst can mean it is wedged, so '
        'check its liveness. unreachable means no connection, or a 503 naming the '
        'store; bad_response means a non-200 or malformed answer (client/route '
        'contract drift). forwarded_ambiguous names the colliding ids. A burst of '
        'another outcome folded into this open alarm is noted in its amendments '
        '(plans/uuid-prefix-resolution-prd.md)'
    ),
)


def _emit_uuid_prefix_fact(fact: dict[str, Any]) -> None:
    """Emit one ``uuid_prefix_detected`` record as a single structured line (INV-2).

    WARNING for the guard's two fail-soft outcomes, INFO otherwise: ``expanded``
    is the designed success path, and a warning per success teaches an operator
    to ignore the channel.
    """
    level = logging.WARNING if fact.get('outcome') in STORM_COUNTED_OUTCOMES else logging.INFO
    logger.log(level, '%s %s', FACT_UUID_PREFIX_DETECTED, json.dumps(fact, sort_keys=True))


def _markup_residue_prose(record: Mapping[str, Any]) -> str:
    """What happened to the call, then a paragraph on who holds its payload.

    The words are ``shared/src/shared/markup_residue_custody.py::residue_prose``'s.
    A kind it has no text for is still filed, hedged, and also logged here, so
    an unfamiliar record is visible in the log as well as in the queue.
    """
    prose = residue_prose(record)
    if prose.call is ResidueCall.UNRECOGNISED:
        logger.warning(
            'markup guard: filing an unrecognised residue kind %r — the '
            'middleware emits something this sink does not know about '
            '(known: %s)',
            record.get('error_type'), sorted(MARKUP_RESIDUE_ERROR_TYPES),
        )
    return f'{prose.outcome}\n\n{prose.custody}'


def _markup_residue_escalation(record: Mapping[str, Any], esc_id: str) -> Escalation:
    """The queue record that holds one residue *record*'s payload, verbatim.

    ``level`` and ``category`` are read from the RECORD rather than restated,
    so the middleware stays the single source of the contract (INV-5). Their
    fallbacks fail toward L2 rather than toward a silently-L0 record nobody
    reads.
    """
    level = int(record.get('level') or 2)
    subject_task_id = record.get('subject_task_id')
    detail = '\n'.join([
        # WHOSE call leaked, FIRST: the record's own `task_id` is the synthetic
        # anchor, not the caller's. `agent_id` comes from the connection's
        # identity header when a tool declares none.
        *residue_header_lines(record),
        # The OWNER that will exit this hold unprompted (INV-7), read off the
        # record: the middleware names it.
        f'owner={record.get("owner")!r}',
        f'tool={record.get("tool")!r}',
        f'field={record.get("field")!r}',
        f'matched_pattern={record.get("matched_pattern")!r}',
        f'raw_value_chars={len(record.get("raw_value") or "")}',
        '',
        _markup_residue_prose(record),
        '',
        'RAW PAYLOAD, VERBATIM AND ENTIRE. '
        'Recover it for the caller if it is still needed, then chase the '
        'harness serialization leak that produced it and '
        f'{MARKUP_RECURRENCE_ROUTING}.',
        '',
        str(record.get('raw_value') or ''),
    ])
    # Task 3550 deliberately does NOT stamp filing_claimant_run_id here: filed
    # under the synthetic _MARKUP_RESIDUE_ANCHOR_TASK_ID and bypassing
    # _chokepoint_or_submit entirely, so no task-workflow incarnation filed it
    # and there is no honest identity to record.
    return Escalation(
        id=esc_id,
        task_id=_MARKUP_RESIDUE_ANCHOR_TASK_ID,
        agent_role=_MARKUP_GUARD_AGENT_ROLE,
        # Derived from `level`, never asserted beside it: the two are one
        # decision (see _MARKUP_RESIDUE_SEVERITY).
        severity=_MARKUP_RESIDUE_SEVERITY if level >= 2 else 'blocking',
        category=str(record.get('category') or 'mcp_markup_residue'),
        # The subject is PREFIXED: a reader scanning summaries alone, which is
        # what the L2 watcher's notification shows, would otherwise have no way
        # to tell whose call leaked.
        summary=(
            f'[{subject_task_id}] ' if subject_task_id else ''
        ) + str(record.get('summary') or ''),
        detail=detail,
        suggested_action=str(record.get('suggested_action') or ''),
        level=level,
    )


# INV-4 storm escape for root-cause OVER-FOLDING (task 3998).  Canonicalising
# the pending-L2 lookup folds more promotes BY DESIGN, so its failure mode is
# over-folding: distinct causes silently merged under one canonical key.  The
# signature is a single L2 addressed by many mutually-DISTINCT pre-canonical
# spellings, counted durably in `Escalation.root_cause_variants` (+ _truncated),
# which stays the primary structured fact (INV-8); this is the notification.
#
# THRESHOLD CALIBRATED AGAINST MEASUREMENT, NOT TASTE: over the live queue
# (data/escalations root + archive, 398 distinct non-empty root_cause keys,
# measured 2026-08-19) there are ZERO canonical classes holding more than one
# spelling.  Five distinct spellings of ONE canonical key is therefore far
# outside the observed baseline.  It also sits well below
# `queue._MAX_ROOT_CAUSE_VARIANTS` = 20, so the cap never decides whether the
# alarm fires.
_ROOT_CAUSE_OVERFOLD_VARIANT_THRESHOLD = 5

# Synthetic anchor, for the same reason as _AMENDMENT_TRUNCATION_ANCHOR_TASK_ID:
# the condition is system-scoped (is the MATCHING rule too loose?) and a burst
# spans tasks, so attributing it to whichever promote crossed the threshold
# would surface an unrelated infra record on that task and could land PENDING on
# an already-terminal one (this helper bypasses the terminal-task chokepoint).
# The affected L2 id is named in the summary and detail instead.
_ROOT_CAUSE_OVERFOLD_ANCHOR_TASK_ID = 'l2-root-cause-overfold'


# Task statuses from which a recovery/redispatch is still possible.  A record
# on a task outside this set pins nothing: there is no recovery to block.
_RECOVERABLE_STATUSES = frozenset({'in-progress', 'blocked'})


async def _annotate_pins_recovery(
    harness: Any,
    escalations: Sequence[Any],
    dicts: list[dict[str, Any]],
    *,
    level: int | None,
    all_pending: Sequence[Any],
) -> None:
    """Stamp ``pins_recovery`` on *dicts* in place, or leave the key ABSENT.

    See ``get_pending_escalations``' docstring for the contract.  The key is
    omitted rather than defaulted to ``[]`` on every path where the answer is
    unknown, because ``[]`` reads as "nothing pins this task" — the esc-3163
    collapse that routes a genuinely-pinned strand down the wrong branch.

    *escalations* is the caller's (possibly ``level``-filtered) VIEW, paired
    positionally with *dicts*.  *all_pending* is the caller's UNFILTERED
    pending read, from which the classification's per-task open set is grouped.
    This function performs NO queue I/O of its own: the caller already read
    every pending record, so re-reading is pure waste (see the group-by below).
    """
    if not dicts:
        return
    # No `if harness is not None` guard: getattr(None, 'scheduler', None) is
    # already None, so the test is redundant AND actively harmful — it narrows
    # `harness` to None for the whole function under pyright (the `else None`
    # arm survives the `scheduler is None` return, since narrowing does not
    # propagate backwards from `scheduler` to `harness`), which is what made
    # the liveness read below a reportOptionalMemberAccess error.
    scheduler = getattr(harness, 'scheduler', None)
    if scheduler is None:
        logger.debug(
            'pins_recovery omitted for %d pending record(s): no orchestrator '
            'harness/scheduler wired in, so task status is unreadable',
            len(dicts),
        )
        return

    task_ids = sorted({e.task_id for e in escalations})
    # Deliberately unguarded.  Scheduler.get_statuses is TOTAL: it wraps its
    # own body and returns ({}, exc) on any failure, logging the traceback
    # itself (scheduler.py:2560).  Its designed failure channel is the `err`
    # slot read just below.  A raise here would mean the duck-typed harness
    # violated that contract — a seam failure, caught once by the call site's
    # guard in get_pending_escalations, not swallowed at DEBUG per call.
    statuses, err = await scheduler.get_statuses(task_ids)
    if err is not None:
        # get_statuses' failure shape is ({}, exc); reading only the dict would
        # make a failed read indistinguishable from "no tasks" and report [].
        logger.debug('pins_recovery omitted: status read failed: %s', err)
        return

    # classify_pins judges a record against its task's WHOLE open set, so a
    # filtered view must not become a filtered classification.  Only a `level`
    # filter narrows that set; without one the selection already IS the full
    # open set for every task it mentions.
    if level is None:
        open_by_task: dict[str, list[Any]] = {}
        for esc in escalations:
            open_by_task.setdefault(esc.task_id, []).append(esc)
    else:
        # The full open set, recovered from the read the CALLER already made
        # rather than re-read here.  `all_pending` is the unfiltered pending
        # list `get_pending_escalations` holds before it narrows to `level`, so
        # this costs zero additional scans — where the loop it replaces cost
        # one full-directory scan per distinct task id, on a dashboard poll.
        #
        # Grouped on the PARSED `esc.task_id` only, never on a filename stem:
        # task_ids may contain hyphens, and queue.py:1266-1272 records that the
        # retired parse-after-last-hyphen derivation was a real bug (task 3238).
        #
        # No try/except here any more, and that is not an oversight.  The guard
        # this replaces wrapped `queue.get_by_task`; with no queue I/O left
        # inside this function there is nothing for it to catch.  Its advertised
        # per-task granularity was also nominal for the only failure that could
        # ever reach it: get_by_task swallows per-file (JSONDecodeError,
        # KeyError, TypeError) at queue.py:485-487, so a corrupt record never
        # raised out of it, while an OSError from read_text() did — and since
        # get_by_task(tid) scanned the WHOLE root for EVERY tid, one unreadable
        # file already degraded every task rather than one.  The single read now
        # backing this is `queue.get_pending()`, which globs the same root with
        # the identical per-file swallow, so it degrades identically; it sits in
        # the caller, where it was already unguarded, and the seam guard at the
        # call site still blankets every line in here.
        wanted = set(task_ids)
        open_by_task = {}
        for esc in all_pending:
            if esc.task_id in wanted:
                open_by_task.setdefault(esc.task_id, []).append(esc)

    reports: dict[str, Any] = {}
    live_by_task: dict[str, bool] = {}
    for tid in task_ids:
        if tid not in open_by_task:
            continue
        # Deliberately unguarded.  is_workflow_active is a dict membership test
        # (harness.py:11182), so it cannot fail for one task id and succeed for
        # the next — a per-task `continue` here would be granularity in name
        # only.  A harness that cannot answer at all is a seam failure, handled
        # once by the call site's guard.
        live = bool(harness.is_workflow_active(tid))
        live_by_task[tid] = live
        # live_claimant_id is unavailable here (the harness exposes no composed
        # claimant id), which classify_pins treats as UNKNOWN and fails safe to
        # pinning for a live-claimant L0.  Fail-safe is the correct direction:
        # this annotation must never under-report a pin.
        reports[tid] = classify_pins(tid, open_by_task[tid], live_claimant=live)

    for esc, d in zip(escalations, dicts, strict=True):
        tid = esc.task_id
        status = statuses.get(tid)
        report = reports.get(tid)
        if status is None or report is None:
            logger.debug(
                'pins_recovery omitted for %s: task %s status/classification unresolved',
                d.get('id'), tid,
            )
            continue
        pins = (
            status in _RECOVERABLE_STATUSES
            and not live_by_task.get(tid, True)
            and esc.id in report.queue_handoff
        )
        d['pins_recovery'] = [tid] if pins else []


def _render_store_identity_block(identity: StoreIdentity) -> str:
    """The store-identity block of ``plans/escalation-store-ambiguity-prd.md`` §6.2."""
    project = 'n/a' if identity.project_id is None else identity.project_id
    return (
        f'THIS ENDPOINT SERVES: {identity.queue_dir} '
        f'(kind={identity.kind}, project={project}).\n'
        'It contains ONLY escalations for that store. A task id belonging to any other\n'
        'project returns an empty result because the record is not HERE — not because it\n'
        'does not exist. To ask whether an escalation was EVER filed for a task\n'
        '(including resolved/archived), use get_task_escalation_history.'
    )


_CANCEL_STATES_PLACEHOLDER = '{CANCEL_STATES}'
_CANCEL_STATES_WIRE_LIST = ' | '.join(
    f"'{state}'" for state in MergeState if state in CANCEL_STATES
)

_Fn = TypeVar('_Fn', bound=Callable[..., Any])


def _render_cancel_states(fn: _Fn) -> _Fn:
    """Write the CANCEL_STATES wire list into *fn*'s docstring, before FastMCP reads it.

    ``str.replace``, never ``str.format``: the docstring holds other braces.
    """
    doc = fn.__doc__ or ''
    if _CANCEL_STATES_PLACEHOLDER not in doc:
        raise ValueError(f'{fn.__qualname__}: no {_CANCEL_STATES_PLACEHOLDER} in its docstring')
    fn.__doc__ = doc.replace(_CANCEL_STATES_PLACEHOLDER, _CANCEL_STATES_WIRE_LIST)
    return fn


def create_server(
    queue: EscalationQueue,
    merge_queue: asyncio.Queue | None = None,
    orch_config: Any = None,
    event_store: Any = None,
    harness: Any = None,
    dedupe_config: DedupeConfig | None = None,
    task_status_lookup: Callable[[str], Awaitable[str | None]] | None = None,
    task_claimant_lookup: Callable[[str], Awaitable[str | None]] | None = None,
    merge_inflight_registry: Any = None,
    startup_sweep: bool = True,
    startup_sweep_now: datetime | None = None,
    store_identity: StoreIdentity | None = None,
    prefix_resolver: PrefixResolver | None = None,
    per_call_projects: Collection[str] = (),
    mismatch_streak_threshold: int = DEFAULT_MISMATCH_STREAK_THRESHOLD,
) -> FastMCP:
    """Create the escalation MCP server with all tools registered.

    *harness* is the running ``orchestrator.harness.Harness``.  When passed,
    it enables the ``release_workflow`` tool which lets external callers
    (humans via /unblock, automation) ask the orchestrator to soft-cancel a
    workflow whose task has been completed out-of-band, and the
    ``clear_verify_host_quarantine`` operator clear.  When omitted (e.g. in
    tests with no orchestrator), both tools report that no orchestrator is
    attached.

    *dedupe_config* controls infra_issue deduplication.  When omitted,
    ``DedupeConfig()`` is used (enabled, 600 s window, infra_issue category).
    Pass ``DedupeConfig(infra_dedupe_enabled=False)`` to disable.

    *task_status_lookup* is an optional async callable ``(task_id) -> str|None``
    that returns the current status of a task.  When provided, ``escalate_blocker``
    and ``escalate_info`` will auto-resolve any escalation whose target task is
    already in a terminal state (``'done'`` or ``'cancelled'``).  When omitted
    (the default), the auto-resolve chokepoint is disabled and all escalations
    are submitted normally.

    *task_claimant_lookup* is the deliberate MIRROR of *task_status_lookup*
    (task 3550): an optional async callable ``(task_id) -> str|None`` returning
    the task's current ``claimant_run_id``.  When provided, ``escalate_blocker``
    and ``escalate_info`` stamp that value onto the filed record's
    ``filing_claimant_run_id``, which is what lets ``escalation.pins`` Link 4
    tell a LIVE agent handoff from one filed by a dead incarnation.  The DB row
    is the right source because it holds the identity ``TaskWorkflow``'s
    dispatch stamp wrote via ``shared.task_claimant.compose_claimant_run_id``,
    so an agent-filed escalation carries the identity of the incarnation that
    dispatched that agent.  When omitted (the default — the standalone
    escalation server, and every caller that predates 3550) the field stays
    ``None``, which ``pins`` reads as UNKNOWN and fails safe to pinning.

    *merge_inflight_registry* is an optional ``InFlightMergeRegistry`` injected
    for testing.  When *merge_queue* is not None and no registry is supplied, a
    fresh registry is created lazily inside this function so it is shared by
    ``merge_request``, ``merge_status`` and ``merge_cancel`` for the lifetime of
    the server.  When
    *merge_queue* is None (escalation standalone — orchestrator not wired) the
    registry is never imported, preserving the standalone import path.

    *startup_sweep* (default True) — when True, runs
    ``sweep.run_startup_sweep(queue.queue_dir)`` at construction time, before
    the server binds, to relocate resolved/dismissed root orphans and loose
    archive files, prune stale dated subdirs and reap orphaned sidecar locks.
    Other processes write the same queue directory concurrently; the
    concurrency contract the sweep honours is stated in the
    ``escalation/src/escalation/sweep.py`` module docstring.  Non-fatal:
    any exception is logged at WARNING level and the server continues binding.
    Pass False in tests that pre-populate the queue and do not want the sweep
    to run.

    *startup_sweep_now* (default None) — injectable reference datetime forwarded
    to ``run_startup_sweep(now=...)`` which in turn forwards it to
    ``archive.prune_archive(now=...)``.  When None, live UTC is used (production
    default).  Pass a fixed datetime in tests to make the prune cutoff
    deterministic and wall-clock-independent.

    *store_identity* (default None) — which store this server serves
    (``escalation.store_identity::StoreIdentity``), passed by both production
    call sites.  When given, one transform appends the PRD §6.2 store-identity
    block to every tool's description; None leaves each description exactly
    its docstring.  It is also read by the optional ``project_root`` guard
    (``escalation.project_root_guard::ProjectRootGuard``,
    ``plans/escalation-store-ambiguity-prd.md`` §6.3): a tool call asserting a
    root this store does not serve is refused; with no identity, nothing is.
    Its ``project_id`` also scopes the uuid-prefix guard below.

    *prefix_resolver* (default None) — ``shared.uuid_prefix_guard``'s
    ``PrefixResolver`` port.  When given, the uuid-prefix guard is registered
    after the markup guard, scoped to ``store_identity.project_id``; a server
    without one is scoped per call through *per_call_projects*.  When omitted,
    no prefix guard is registered.

    *per_call_projects* (default empty) — the project ids a call on a store
    without its own project (the reconciliation store) may scope the
    uuid-prefix guard to, by naming one in its ``X-Escalation-Project``
    request header (``shared/src/shared/escalation_project_scope.py``).  An
    absent header, or one naming a project outside this set, leaves the call
    unscoped (``resolver='no_project'``): a project is never guessed.  Passing
    it with a project identity raises ValueError.  It scopes only the prefix
    guard.

    *mismatch_streak_threshold* (default 5) — how many refused assertions of
    one ``project_root`` within the streak's window file (or fold) ONE
    ``infra_issue`` L1 into this server's own queue
    (``escalation.mismatch_streak::MismatchStreak``).
    """
    mcp = FastMCP('escalation', instructions=ESCALATION_SERVER_INSTRUCTIONS)
    if store_identity is not None:
        mcp.add_transform(
            AppendToEveryToolDescription(_render_store_identity_block(store_identity))
        )

    # --- Leaked tool-call envelope markup (task 3690, PRD section 4 C2) ---
    #
    # Registered HERE, immediately after the server exists and before any
    # @mcp.tool() below, so every tool on this server is covered by one
    # registration and a tool added later cannot miss it.
    #
    # FORWARD_REPAIR, not REJECT_WITH_REPAIR, and the reason is C2's own: a
    # lost escalate_info STRANDS A TASK (INV-6). Where bouncing a caller costs
    # more than proceeding, the guard repairs in place and warns rather than
    # refusing. The tier is passed EXPLICITLY as a keyword because INV-1 makes
    # it a registration-time DECLARATION — never inferred per call from the
    # shape of the damage or from a tool's name.
    #
    # exempt_tools is likewise written out even though frozenset() is the
    # default: an exemption is a declaration, and spelling it makes a future
    # tool addition on this server a DECISION rather than an omission. No tool
    # here legitimately carries envelope literals as data — the
    # scan_memory_content case that motivates exemptions lives on fused-memory
    # (sibling task 4458). A name added here would match BARE (`escalate_info`,
    # never the agent-facing mcp__escalation__escalate_info spelling the
    # specimen corpus records), because context.message.name is the in-server
    # name and a declaration that fails open is worse than none.
    #
    # strict_input_validation is deliberately NOT set (PRD boundary row B15):
    # with it on the SDK jsonschema-validates before FastMCP's handler, the
    # middleware chain is never entered, and every required-parameter leak
    # becomes silently unrepairable.
    def _emit_markup_fact(fact: dict[str, Any]) -> None:
        """Emit the ``markup_detected`` record itself, as ONE structured line.

        INV-2: every outcome emits the fact, and no consumer re-derives it by
        log-scraping.  The middleware already logs a human-readable WARNING for
        an operator reading the stream, so duplicating that prose here would add
        a second thing to read and still nothing to parse.  This emits the
        RECORD — greppable by its own name, then ``json.loads``-able whole.

        Never raises by construction (``json.dumps`` over a flat record of
        strings and ``None``s), and the middleware invokes every sink
        defensively anyway: a sink that raised would be logged and would not
        change the caller's outcome.
        """
        logger.info('%s %s', FACT_MARKUP_DETECTED, json.dumps(fact, sort_keys=True))

    def _file_markup_residue(record: dict[str, Any]) -> str | None:
        """Persist a residue record of either kind, or report a storm burst.

        The escalation channel the guard writes to (C2 L187 / INV-7).  Returns
        the queued id as a ``str`` — the middleware propagates it to the
        caller so it can point an operator at its own preserved data, and
        treats a non-``str`` as reporting no id.  A residue the queue cannot
        take goes whole to
        ``shared/src/shared/markup_residue_custody.py::log_unpreserved_residue``
        and reports no id.

        THE QUEUE IS WRITTEN DIRECTLY, and both halves of that are deliberate:

        * NOT through ``escalate_info``/``escalate_blocker``.  Those re-enter
          this same middleware, and a residue payload is BY CONSTRUCTION full of
          envelope markup — it would be detected, refused, and recursed on.
        * NOT through ``_submit_or_dedupe``.  Folding a residue record into a
          pending parent destroys the raw payload the record exists to preserve.
          (Its born-at-L2 branch would in fact bypass dedupe for this severity;
          calling ``queue.submit`` directly is that branch's own mechanism, used
          without depending on a severity check to keep choosing it.)

        Blocking file I/O inside an async caller, matching every other write on
        this server: ``escalate_info`` reaches ``queue.submit`` the same way.
        """
        error_type = record.get('error_type')
        if error_type == MARKUP_STORM_ERROR_TYPE:
            return file_storm_once(queue, _MARKUP_STORM_ALARM, record)
        try:
            return queue.submit(_markup_residue_escalation(
                record, queue.make_id(_MARKUP_RESIDUE_ANCHOR_TASK_ID),
            ))
        except Exception:
            log_unpreserved_residue(
                logger, record,
                why='the escalation queue could not take it', exc_info=True,
            )
        return None

    mcp.add_middleware(MarkupGuardMiddleware(
        policy=RepairPolicy.FORWARD_REPAIR,
        exempt_tools=frozenset(),
        # C2 L187 / INV-7. Without this the guard logs "no escalation_sink is
        # wired, so the residue of %r will not be preserved anywhere" and the
        # refusal DESTROYS the caller's payload — which for a leak that is by
        # construction an agent emitting text it cannot re-emit identically is
        # not something a retry recovers. The queue is in-process here, so this
        # server is the one place the residue can actually be preserved.
        escalation_sink=_file_markup_residue,
        fact_sink=_emit_markup_fact,
        # Attribution only, never a gate: the same header stamp_triage reads.
        host_attribution=lambda: HostAttribution(
            agent_id=get_http_headers().get(_IDENTITY_HEADER),
        ),
    ))
    # --- Truncated-uuid citations (PRD uuid-prefix-resolution §4-C3) ---
    # After the markup guard, so a parameter it recovers is scanned too (B15).
    # Every tool forwards on ambiguity, because losing an escalation is worse
    # than the defect.
    # Project scope: shared/src/shared/escalation_project_scope.py::escalation_project_for
    prefix_project_for = escalation_project_for(
        store_identity.project_id if store_identity is not None else None,
        per_call_projects,
    )
    if prefix_resolver is not None:
        mcp.add_middleware(UuidPrefixGuardMiddleware(
            prefix_resolver,
            prefix_project_for,
            exempt_tools=frozenset(),
            forward_on_ambiguity_tools=_ESCALATION_SERVER_TOOL_NAMES,
            escalation_sink=lambda record: file_storm_once(
                queue, _UUID_PREFIX_STORM_ALARM, record
            ),
            fact_sink=_emit_uuid_prefix_fact,
        ))
    # Any tool call missing a required argument gets a structured refusal
    # instead of pydantic's raw text (shared/src/shared/mcp_missing_arguments.py).
    mcp.add_middleware(MissingArgumentMiddleware())

    cfg = dedupe_config if dedupe_config is not None else DedupeConfig()
    queue_kind = queue_kind_of(store_identity)

    # --- Optional project_root assertion (PRD §6.3) ---
    # Sync tools call check() directly: FastMCP already runs them on a worker
    # thread.  Async tools await check_off_loop().
    project_root_guard = ProjectRootGuard(
        store_identity,
        MismatchStreak(queue, threshold=mismatch_streak_threshold),
        _project_root_refusal,
    )

    # --- Startup sweep (before binding; other processes write this queue concurrently) ---
    if startup_sweep:
        try:
            _sweep.run_startup_sweep(queue.queue_dir, now=startup_sweep_now)
        except Exception as _e:
            logger.warning('startup queue sweep failed (non-fatal): %s', _e)

    # --- Per-branch in-flight de-dup registry for merge_request ---
    # Lazily imported so escalation's standalone typecheck env (which does not
    # have orchestrator on its path) never triggers the import.  The import only
    # fires when merge_queue is wired, i.e. we are running inside the orchestrator
    # process where orchestrator is always importable.
    _registry = merge_inflight_registry
    if merge_queue is not None and _registry is None:
        from orchestrator.merge_lane import (
            InFlightMergeRegistry,
        )
        _registry = InFlightMergeRegistry()
    del merge_inflight_registry  # one registry, one name: every tool below reads _registry

    # Server-side durable-intent waiter store (β1 D2/I5).
    # Keyed by request_id; each entry is a WaiterRecord holding the shielded
    # future.  Cleaned up automatically via future.add_done_callback when the
    # entry resolves or is cancelled.  β2 (merge_cancel) looks up entries here
    # to cancel a specific in-flight request by id.
    _waiters: dict[str, Any] = {}

    # --- Shared submit/dedupe helper ---

    async def _submit_or_dedupe(esc: Escalation) -> dict[str, Any]:
        """Submit *esc* to the queue, or fold it into an existing pending parent.

        Delegates to ``dedupe.submit_or_dedupe_off_loop``, which centralises
        the gate + TOCTOU logic — its sync sibling ``submit_or_dedupe`` is the
        same composition, so recon (A7b) reuses the orchestration without
        duplication.  The off-loop variant is the one this server wants
        because every tool here runs on the ORCHESTRATOR's event loop; which
        half hops and why the other must not is stated once beside that
        function.

        Born-at-L2 escalations (``esc.severity in BORN_AT_L2_SEVERITIES``) are
        bypassed from deduplication: they need their own on-disk record stamped
        ``level=2``.  Folding them into an existing parent (which retains its
        original lower level) would silently drop the L2 routing signal.

        Response shapes (from dedupe.submit_or_dedupe).  ``level`` is present on
        every branch:
        - Queued:        ``{'id': esc_id, 'status': 'queued', 'level': <persisted>}``
        - Auto-resolved/dismissed (the record was NOT pending after the write,
          e.g. a concurrent sweep won the race): ``{'id', 'status',
          'resolution', 'resolved_by', 'level'}``.  Task 3236: both this
          function's L2 branch and dedupe.submit_or_dedupe report OBSERVED
          post-write state rather than write intent.
        - Unpersisted: ``{'id', 'status': 'accepted_unpersisted',
          'persist_check', 'level'}`` when the post-write re-read could not
          confirm the write, so the filer keeps driving its blocked task rather
          than standing down; see
          ``escalation/src/escalation/dedupe.py::attach_or_submit``, which
          produces it, and through it
          ``queue.py::observed_submit_response`` (task 5368).  Local to THIS
          function: the L2 branch above never consults the dedupe gate, so an
          L2 re-file cannot fold either.
        - Dedup-skipped: ``{'id': parent_id, 'status': 'dedup_skipped',
                            'parent_id': parent_id, 'child_id': esc.id,
                            'level': esc.level}``
          (never returned for L2 escalations — they always produce 'queued')

        Cross-task resume contract: see DESIGN.md "Escalation cross-task dedupe"
        — the child re-runs on its next workflow invocation; no per-child wake
        signal is emitted.
        """
        # L2 escalations bypass deduplication: their level=2 stamp must be
        # preserved on an independent on-disk record (see docstring above).
        if esc.severity in BORN_AT_L2_SEVERITIES:
            esc_id = queue.submit(esc)
            # Task 3236: this branch does NOT route through dedupe, so it needs
            # the observed-state response separately (still carrying esc.level,
            # so the 'level' echo is never missing).
            return _observed_submit_response(queue, esc_id, fallback_level=esc.level)
        return await _dedupe_submit_or_dedupe_off_loop(queue, esc, cfg)

    # --- Amendment-truncation storm escape (INV-4, task 3997) ---

    # PROCESS-LOCAL and per-instance BY CONSTRUCTION.  StormCounter documents
    # its state as resetting on restart and not bleeding between servers (or
    # between tests), and server.py otherwise holds zero module-level mutable
    # state — every module-level name above is a frozen constant.  Keeping the
    # counter in this closure is what preserves that property.
    _amendment_truncation_storm = StormCounter()

    # --- promote_to_l2 find -> write serialisation (task 5648) ---

    # Same PROCESS-LOCAL, per-instance-BY-CONSTRUCTION reasoning as the
    # StormCounter above, and the same reason for living in this closure:
    # server.py holds zero module-level mutable state.  A module-level lock
    # would also bind two create_server instances in one test session to one
    # critical section.
    #
    # WHY THIS SITE IS SERIALISED AND THE `escalate_*` PATH IS NOT.  The two
    # differ in what a lost atomicity COSTS, not in how likely it is.  A missed
    # L0 fold costs one extra pending record, which find_dedupe_parent's own
    # contract already tolerates and which several other writer PROCESSES
    # against this queue root can already produce.  A duplicate L2 is a
    # duplicate HUMAN PAGE: nothing downstream folds it, promote_to_l2 is the
    # SOLE minting path for a root_cause (further narrowed by the
    # PROMOTE_ALLOWED identity gate), and this file already refuses a
    # root_cause that canonicalises to empty precisely because duplicate L2s
    # are a defect worth rejecting input over.
    #
    # Holding it across the hop reproduces the inline code's mutual exclusion
    # exactly while freeing the loop, so it is strictly better than what was
    # here before and imposes no new constraint.
    #
    # What it does NOT claim: it is per-PROCESS.  A cross-process minter is
    # still covered by the existing find -> update race fall-through below
    # ("pending L2 disappeared during member-update"), which stays.
    _promote_lock = asyncio.Lock()

    async def _report_amendment_truncation_storm(l2_id: str) -> None:
        """File ONE info escalation when amendment truncation BURSTS.

        Called by both amendment writers' tools — a ``promote_to_l2`` fold and
        an explicit ``amend_escalation`` — whenever their write shed entries.
        ``escalation/src/escalation/amendments.py::append_amendment_capped`` already
        counts every dropped amendment on the record itself
        (``amendments_truncated``) and logs a WARNING.  The
        counter stays the PRIMARY structured fact — the contract is assertable
        from the record, never by log-scrape (INV-8) — but a WARNING has no
        audience.  This is the rate-thresholded NOTIFICATION layered on top,
        which is what INV-4 asks for: a hearer, at a threshold.

        Deliberately lives here and not in ``queue.py``.  That module is a pure
        storage leaf, and a self-file from inside a locked amendment write would
        re-enter ``make_id``/``submit``/``_atomic_write`` while still holding
        ``escalation_id_lock``.  Both callers await this outside that flock.

        PURELY ADDITIVE, NEVER FATAL, mirroring the house analogues
        ``emit_markup_storm_escalation`` and
        ``emit_residual_candidate_key_escalation``: nothing raised in here may
        fail the write that triggered it.  A dropped report costs a
        notification; a raised one would cost the fold or the amend.

        Filed under ``_AMENDMENT_TRUNCATION_ANCHOR_TASK_ID``, following the same
        analogues, because the condition is system-scoped rather than a property
        of whichever task's promote crossed the threshold.  The affected L2 ids
        are named in the summary and detail instead.
        """
        try:
            storm = _amendment_truncation_storm.record(
                threshold=_AMENDMENT_TRUNCATION_STORM_THRESHOLD,
                window_seconds=_AMENDMENT_TRUNCATION_STORM_WINDOW_SECONDS,
                # The label is load-bearing, not decoration: it is what lets the
                # report name WHICH L2s truncated instead of blaming whichever
                # call happened to cross the threshold.
                label=l2_id,
            )
            # None means below threshold, or a previous fire is still inside the
            # window (one report per window, so a runaway escalates once).
            if storm is None:
                return
            labels = ', '.join(storm['labels']) or l2_id
            # Task 3550: unstamped by design — synthetic anchor task id and
            # severity='info' (pins Link 1 -> NON_PINNING), so the filing
            # identity is never read, and no incarnation filed it anyway.
            # The mint runs OFF the loop, here and at the four other
            # write-path sites.  `make_id` is scan-free in steady state, but on
            # the ABSENT-counter branch — which its own docstring says every
            # brand-new id-namespace key's FIRST mint takes — it reconciles via
            # `_recover_seq_from_disk`, which globs the queue root AND rglobs
            # the whole archive subtree.  Measured on the live root
            # (2026-09-21): 8,421 dirents, 3,913 archived records across 30
            # dated subdirs, ~12.6 ms per new key — the same order as the
            # 13.12 ms pending scan task 4391 moved, and growing with lifetime
            # count and archive retention the same way.  2,222 counters live
            # there now, i.e. 2,222 first mints already paid it on the
            # orchestrator's loop.
            #
            # No added serialisation, because none is needed: the whole
            # read -> increment -> durable write already runs inside
            # `escalation_id_lock(queue_dir, f'esc-{key}.seq')`, and `make_id`'s
            # docstring already states that concurrent minters under one key
            # serialise on that stable sidecar inode and never observe the same
            # counter value.  `fcntl.flock` is per-open-file-description, so
            # hopping merely adds in-process threads to a set the lock was
            # already built to cover.  The yield point it introduces sits
            # between validation and the `Escalation` construction and touches
            # no other shared state.
            #
            # Why the WRITES beside it stay inline is a different argument, and
            # it lives beside `dedupe.submit_or_dedupe_off_loop`.
            esc_id = await asyncio.to_thread(
                queue.make_id, _AMENDMENT_TRUNCATION_ANCHOR_TASK_ID,
            )
            await _submit_or_dedupe(Escalation(
                # Filed under the synthetic anchor, NOT the triggering promote's
                # task_id — see _AMENDMENT_TRUNCATION_ANCHOR_TASK_ID.
                id=esc_id,
                task_id=_AMENDMENT_TRUNCATION_ANCHOR_TASK_ID,
                agent_role='escalation-server',
                # A report about lost framing is a notification, not a page:
                # 'info' keeps it off the born-at-L2 human-direct route.
                severity='info',
                category='infra_issue',
                summary=(
                    f"L2 amendment truncation storm: {storm['count']} truncations "
                    f"in {storm['window_seconds']}s "
                    f"(threshold {storm['threshold']}); L2s: {labels}"
                ),
                detail=(
                    f"OBSERVED: {storm['count']} amendment truncations within "
                    f"{storm['window_seconds']}s across L2 escalation(s): {labels}.\n"
                    f"Each truncation drops the OLDEST entry of that L2's "
                    f"`amendments` list at the "
                    f"escalation/src/escalation/amendments.py::MAX_AMENDMENTS cap; the "
                    f"record's own `amendments_truncated` field holds the durable "
                    f"per-L2 total, and its own root_cause/detail/options/summary "
                    f"are never touched.\n"
                    f"Hypothesis: either the cap is too low for the live fold "
                    f"rate, or root-cause matching is over-folding unrelated L1 "
                    f"clusters into one L2."
                ),
                suggested_action=(
                    'Read the named L2s and compare each record\'s own framing '
                    'against its amendments to judge whether those folds belong '
                    'together; then either raise '
                    'escalation/src/escalation/amendments.py::MAX_AMENDMENTS or tighten '
                    'root-cause matching.'
                ),
            ))
        except Exception as e:  # pragma: no cover - defensive, never fatal
            logger.exception(
                'amendment-truncation storm report failed for L2 %s (non-fatal): %s',
                l2_id, e,
            )

    async def _report_root_cause_overfold(l2_id: str, variants: int) -> None:
        """File ONE info escalation when *l2_id* reaches the distinct-spelling threshold.

        ``queue.add_members_to_l2`` already accumulates every DISTINCT
        pre-canonical root_cause spelling on the record itself
        (``root_cause_variants`` / ``root_cause_variants_truncated``).  Those
        counters stay the PRIMARY structured fact — assertable from the record,
        never by log-scrape (INV-8) — and this is the thresholded NOTIFICATION
        layered on top, which is what INV-4 asks for: a hearer, at a threshold.

        WHY A PER-RECORD CROSSING, NOT A ``StormCounter`` RATE (the one place
        this deliberately diverges from ``_report_amendment_truncation_storm``,
        which it otherwise copies line for line): the two conditions have
        different shapes.  Truncation is an EVENT that bursts across many L2s, so
        a rate-in-a-window counter fits it.  Over-folding is an ACCUMULATION on
        ONE record — "this single cluster has now been addressed by five mutually
        distinct spellings of one canonical key" — which a rate window would
        either miss (slow accumulation) or spam (fast one).  Because the count is
        monotone and increments by one, the caller's
        ``variant_added and variants == THRESHOLD`` test fires exactly once per
        L2 by construction, with no extra suppression state to keep.

        WHY THE TRUNCATION REPORT DOES NOT ALREADY COVER THIS: it only fires once
        an L2 has blown the 20-entry amendment cap, so it is deaf to an over-fold
        at five or six distinct causes — exactly the range this one hears.

        Fleet-wide burst control is still present and free: ``severity='info'`` /
        ``category='infra_issue'`` routes through ``_submit_or_dedupe``, so a
        hundred simultaneous crossings fold under ``summary_dedupe_key``'s
        first-three-token key.  That is why the summary's LEADING tokens are kept
        stable and the L2 id placed later in the string.

        PURELY ADDITIVE, NEVER FATAL, like its neighbour: a dropped report costs
        a notification; a raised one would cost the fold.
        """
        try:
            esc_id = await asyncio.to_thread(
                queue.make_id, _ROOT_CAUSE_OVERFOLD_ANCHOR_TASK_ID,
            )
            await _submit_or_dedupe(Escalation(
                # Synthetic anchor, NOT the triggering promote's task_id — see
                # _ROOT_CAUSE_OVERFOLD_ANCHOR_TASK_ID.
                id=esc_id,
                task_id=_ROOT_CAUSE_OVERFOLD_ANCHOR_TASK_ID,
                agent_role='escalation-server',
                # A report about matching precision is a notification, not a
                # page: 'info' keeps it off the born-at-L2 human-direct route.
                severity='info',
                category='infra_issue',
                # Leading tokens FIXED so a fleet-wide burst folds under one
                # dedupe parent; the varying parts come after.
                summary=(
                    f'L2 root-cause over-fold suspected: {variants} distinct '
                    f'root_cause spellings folded into one L2 ({l2_id})'
                ),
                detail=(
                    f'OBSERVED: L2 escalation {l2_id} has now been addressed by '
                    f'{variants} mutually DISTINCT pre-canonical root_cause '
                    f'spellings that all canonicalise to the same key (threshold '
                    f'{_ROOT_CAUSE_OVERFOLD_VARIANT_THRESHOLD}).\n'
                    f'The spellings themselves are on the record in '
                    f'`root_cause_variants`; the TRUE distinct total is '
                    f'len(root_cause_variants) + root_cause_variants_truncated, '
                    f'and the L2\'s own root_cause/detail/options/summary are '
                    f'never touched by a fold.\n'
                    f'MEASURED BASELINE: across the live queue (398 distinct '
                    f'non-empty root_cause keys, 2026-08-19) ZERO canonical '
                    f'classes hold more than one spelling, so this is far '
                    f'outside the observed norm.\n'
                    f'Hypothesis: root-cause canonicalisation is OVER-folding — '
                    f'merging genuinely distinct causes under one canonical key '
                    f'— rather than the same cause simply being re-spelled by '
                    f'successive watcher rotations.'
                ),
                suggested_action=(
                    f'Read {l2_id} and compare its `root_cause_variants` entries '
                    'against each other: if they name genuinely different causes, '
                    'the canonicalisation policy in escalation/canonical.py is '
                    'too aggressive and the wrongly-merged members need splitting '
                    'into separate L2s; if they are re-spellings of one cause, '
                    'this is working as intended and the report can be dismissed.'
                ),
            ))
        except Exception as e:  # pragma: no cover - defensive, never fatal
            logger.exception(
                'root-cause over-fold report failed for L2 %s (non-fatal): %s',
                l2_id, e,
            )

    # --- Terminal-task chokepoint helper ---

    async def _chokepoint_or_submit(
        esc: Escalation,
        terminal_state_is_the_bug: bool,
    ) -> dict[str, Any]:
        """Auto-resolve *esc* if the target task is already terminal, else submit normally.

        Gate order (first match wins, all others fall through to _submit_or_dedupe):
          0. eval-lane provenance (shared.eval_lane) → contain: file as resolved
               with resolution_action='close_only' via submit_resolved before
               ANY other gate or lookup, so no argument can mint it pending or
               at L2
          (claimant stamp, then) esc.note_to_file → file_note_to_file: resolved
               note-to-file, archived; no downgrade, gate 1-4 or dedupe runs
          1. terminal_state_is_the_bug=True  → bypass (submit normally)
          2. category == 'review_suggestions' → bypass (A4b owns this category)
          3. task_status_lookup is None       → bypass (chokepoint disabled)
          4. await task_status_lookup(task_id):
               done/cancelled → auto-resolve via submit_resolved (single write,
                              single callback), return minimal {id, status,
                              resolution, resolved_by} dict; blocker adds 'action'
               any other status or None → submit normally
          On any exception from the lookup: fail-open to _submit_or_dedupe (never drop).
        """
        eval_lane_reason = eval_lane_provenance(esc.task_id, esc.worktree)
        if eval_lane_reason is not None:
            logger.info(
                'Eval-lane containment: filing %s as resolved (%s); task_id=%r '
                'agent_role=%r severity=%r level=%r',
                esc.id, eval_lane_reason, esc.task_id, esc.agent_role,
                esc.severity, esc.level,
            )
            esc.resolution_action = 'close_only'
            contained = queue.submit_resolved(
                esc,
                f'contained: eval-lane artifact ({eval_lane_reason}); not a '
                'production signal, the eval measurement is scored from the '
                'cell result artifacts',
                resolved_by=EVAL_LANE_CONTAINMENT_RESOLVER,
                resolution_class=NOTE_TO_FILE_CLASS if esc.note_to_file else 'benign',
            )
            return {
                'id': contained.id,
                'status': contained.status,
                'resolution': contained.resolution,
                'resolved_by': contained.resolved_by,
                'level': contained.level,
            }

        # Task 3550 — stamp the FILING incarnation, ABOVE everything else that
        # can leave a record OPEN.
        #
        # Placement is the whole design: this runs before the C4/D3 downgrade,
        # before the born-at-L2 `esc.level = 2` assignment, and before all four
        # numbered gates, so every exit path that can leave a record open
        # carries the identity — the two bypass gates, the lookup-disabled
        # gate, _submit_or_dedupe, the fail-open except branch below — and so
        # does the terminal-task submit_resolved auto-resolve.  Only Gate 0
        # above precedes it: a contained record is filed resolved, and
        # `escalation.pins.classify_pins` reads only open records.
        #
        # `escalation.pins` Link 4 reads this to tell a LIVE agent handoff from
        # one filed by a dead incarnation.  None means UNKNOWN, which pins
        # fails safe to pinning — so every degraded path here leaves it None
        # rather than inventing a value.
        if task_claimant_lookup is not None and not esc.filing_claimant_run_id:
            # Never overwrite a caller-supplied value.
            try:
                _claimant = await task_claimant_lookup(esc.task_id)
            except Exception as exc:
                # Same fail-open discipline as gate 4's status lookup: a
                # filing must NEVER be dropped because an identity lookup
                # broke.  Loud, not silent — the record is named at WARNING.
                logger.warning(
                    'task_claimant_lookup raised for task %s, leaving filing '
                    'identity unknown: %s',
                    esc.task_id, exc,
                )
            else:
                # Normalise blank/whitespace-only to None so an empty string
                # never reaches pins._norm_id as a pseudo-value.
                esc.filing_claimant_run_id = (_claimant or '').strip() or None

        if esc.note_to_file:
            return file_note_to_file(queue, esc)

        # C4/D3: Agent-role severity downgrade — runs FIRST, before the born-at-L2
        # stamp, so the existing level=2 gate and the _submit_or_dedupe L2-bypass
        # both naturally observe 'blocking' and route the downgraded record through
        # the normal L0 + dedupe path.  Harness sentinel roles (harness-* /
        # orchestrator-*) are exempt and keep their born-at-L2 routing.
        if esc.severity in BORN_AT_L2_SEVERITIES and not _is_harness_sentinel_role(esc.agent_role):
            _original_severity = esc.severity
            esc.severity = 'blocking'
            # Marker appended (not prepended) so summary_dedupe_key's first-three-token
            # slice stays equal to the original summary's key.  Downgraded criticals
            # then fold into the equivalent normally-filed 'blocking' parent, and
            # unrelated issues with the same first two words don't false-merge on a
            # constant leading '[downgraded:...]' token (PRD C4 — marker on the
            # summary line, placed at the suffix to preserve the key).
            # Known edge case: summaries with fewer than 3 real tokens have the
            # marker leak into the dedupe key (e.g. 'lost link' → key becomes
            # ('lost','link','downgradedcritical') vs. ('lost','link')), so a
            # downgraded short-summary won't fold into its blocking parent.
            # Impact: missed dedupe for short one-line summaries only (no data
            # corruption).  A marker-aware fix in summary_dedupe_key (dedupe.py)
            # — stripping a trailing '[downgraded:...]' before the 3-token slice —
            # would close this gap; out of scope for α2.
            esc.summary = f'{esc.summary} [downgraded:{_original_severity}]'
            logger.warning(
                'Downgraded severity %r → blocking for agent_role=%r task_id=%r (C4/D3)',
                _original_severity, esc.agent_role, esc.task_id,
            )

        # Severity gate: critical/urgent escalations are born at L2, bypassing
        # the auto-watcher and routing straight to a human (BORN_AT_L2_SEVERITIES).
        # This runs before all other gates so the on-disk record is stamped level=2
        # on every path: queued normally, auto-resolved via submit_resolved, or any
        # gate bypass.  L2 escalations also skip deduplication in _submit_or_dedupe
        # so they are never silently folded into a lower-level parent.
        # After the downgrade above, only sentinel-filed criticals/urgents reach here.
        #
        # Task 3236 ordering dependency — do NOT move this above the Escalation
        # construction in escalate_blocker.  That tool now accepts an explicit
        # `level` (restricted to {0, 1}), stamped at construction time; because
        # this assignment runs AFTER construction, the born-at-L2 severity route
        # keeps precedence over any explicitly passed level, which is the
        # intended precedence and is pinned by
        # test_server.py::TestEscalateBlockerLevelParam.
        if esc.severity in BORN_AT_L2_SEVERITIES:
            esc.level = 2

        # Gate 1: semantic bypass — this escalation is expected even for terminal tasks
        if terminal_state_is_the_bug:
            return await _submit_or_dedupe(esc)

        # Gate 2: review_suggestions is owned by A4b
        if esc.category == 'review_suggestions':
            return await _submit_or_dedupe(esc)

        # Gate 3: chokepoint disabled (no lookup injected)
        if task_status_lookup is None:
            return await _submit_or_dedupe(esc)

        # Gate 4: query task status; fail-open on any error
        try:
            status = await task_status_lookup(esc.task_id)
        except Exception as exc:
            logger.warning(
                'task_status_lookup raised for task %s, failing open: %s',
                esc.task_id, exc,
            )
            return await _submit_or_dedupe(esc)

        if status in {'done', 'cancelled'}:
            # Atomic submit-as-resolved: single file write, single resolve callback,
            # no transient pending intermediate.  Bypass _submit_or_dedupe to avoid
            # folding into a dedupe parent and resolving the wrong record.
            # Returns minimal shape: {id, status, resolution, resolved_by}.
            # The blocker wrapper adds 'action' separately.
            # resolution_class='benign' is explicit (not left to the tier-default
            # fallback): the underlying task was already terminal at filing time,
            # so no action was needed or taken beyond this auto-close — the Seam-1
            # definition of benign — and this resolver isn't in the reaper-sweep
            # tier, so an unstamped record here would otherwise be misread as
            # 'actionable' by the effective_benign() proxy.
            resolved = queue.submit_resolved(
                esc,
                f'auto-resolved: task already terminal (status={status})',
                resolved_by=PRE_SUBMIT_CHECK_RESOLVER,
                resolution_class='benign',
            )
            return {
                'id': resolved.id,
                'status': resolved.status,
                'resolution': resolved.resolution,
                'resolved_by': resolved.resolved_by,
                # Task 3236: `resolved` is the persisted record, so echoing its
                # level costs no read and keeps the documented 'level' echo
                # present on this branch too.
                'level': resolved.level,
            }

        # Non-terminal or unknown status → submit normally
        return await _submit_or_dedupe(esc)

    # --- Agent-side tools ---

    @mcp.tool()
    async def escalate_info(
        task_id: str,
        agent_role: str,
        category: str,
        summary: str,
        severity: str = 'info',
        detail: str = '',
        suggested_action: str = '',
        worktree: str | None = None,
        workflow_state: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        terminal_state_is_the_bug: bool = False,
        project_root: str | None = None,
        note_to_file: bool = False,
    ) -> dict[str, Any]:
        """Report a non-blocking observation. The agent continues working after this call.

        Categories: scope_violation, design_concern, cleanup_needed,
        dependency_discovered, risk_identified, infra_issue.  Any category must
        be a registered ``escalation.categories.EscalationCategory`` value; an
        unregistered one is rejected with an ``{'error': ...}`` response naming
        the closest registered values.

        *severity* defaults to ``'info'``.  Pass ``'critical'`` or ``'urgent'`` to
        create a born-at-L2 escalation (``models.BORN_AT_L2_SEVERITIES``) that
        bypasses the auto-watcher and routes directly to a human.
        Eval-lane filings (an eval fixture task id or an eval-worktree path, see
        ``shared/src/shared/eval_lane.py``) are filed already-resolved whatever
        the severity, and never reach L1/L2.

        *severity* must be one of ``models.KNOWN_SEVERITIES``
        (``'info'``, ``'blocking'``, ``'critical'``, ``'urgent'``).  Unknown values
        (including case variants such as ``'INFO'`` or ``'CRITICAL'``) are rejected
        with an ``{'error': ...}`` response so misconfigured callers get immediate
        feedback rather than silently-misrouted L0 escalations.

        *terminal_state_is_the_bug* — set True when the escalation is expected even
        if the target task is already terminal (bypasses the auto-resolve chokepoint).

        *evidence* — optional list of structured raw-OBSERVATION entries, each a
        ``{observation, measured_at, ref}`` dict (e.g. the HEAD SHA at measurement,
        a ref listing, a rerun result, a raw exit code).  Stored and returned
        verbatim (no shape validation).  State OBSERVATIONS as fact — in
        ``summary``, ``detail`` and each ``evidence.observation`` record only what
        was measured, never an unverified cause.  Put any causal diagnosis on a
        clearly-marked hypothesis line (prefix ``Hypothesis:``), never asserted as
        fact.  A single observation is not sufficient to recommend a destructive
        intervention (a ref move / rewind) — re-run or re-measure first.

        *note_to_file* — set True for a record that requests nothing: a note
        kept for the archive.  Info severity only; any other severity is
        refused with ``code='note_to_file_requires_info'`` and nothing is
        written.  The note is filed resolved (``resolution_class:
        note-to-file``) and archived at filing, so no reviewer, steward or
        watcher reads it, and the task is untouched.

        Response shape (``level`` is present on every branch):
        - Note to file:           ``{id, status, resolution_class, level}``
          where status='resolved' and resolution_class='note-to-file'
        - Queued (task alive):    ``{id, status, level}``  where status='queued'
        - Deduped (folded):       ``{id, status, parent_id, child_id, level}``
          (L2 escalations are never deduped — they always produce 'queued')
        - Auto-resolved (terminal task): ``{id, status, resolution, resolved_by, level}``
        - Already resolved/dismissed at filing time (a concurrent resolver or
          sweep won the race): ``{id, status, resolution, resolved_by, level}``
          with the record's REAL status — the response reports observed
          post-write state, never write intent (task 3236).
          Callers needing the full record can call get_escalation(id).
        - Unpersisted (task 5368): ``{id, status: 'accepted_unpersisted',
          persist_check, level}``.  A post-write re-read could not confirm the
          write, so nothing is guaranteed on disk for a drain to find.
          ``persist_check`` is ``'absent'`` (nothing for that id is on disk)
          or ``'unreadable'`` (a read was attempted and yielded no record — a
          torn write reads this way — so its state is unknown).  This path carries no
          ``action`` key — that is only on the blocker path — so an info filer
          simply carries on, as it already does on every other branch.
        """
        if (refusal := await project_root_guard.check_off_loop(project_root)) is not None:
            return refusal
        if severity not in KNOWN_SEVERITIES:
            return {
                'error': (
                    f'invalid severity {severity!r}; '
                    f'expected one of {sorted(KNOWN_SEVERITIES)}'
                ),
            }
        try:
            require_registered_category(category)
        except UnregisteredEscalationCategory as exc:
            return {'error': str(exc)}
        if note_to_file and (refusal := note_to_file_refusal(severity)) is not None:
            return refusal
        esc_id = await asyncio.to_thread(queue.make_id, task_id)
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role=agent_role,
            severity=severity,
            category=category,
            summary=summary,
            detail=detail,
            suggested_action=suggested_action,
            worktree=worktree,
            workflow_state=workflow_state,
            evidence=cast(list[EvidenceEntry], evidence or []),
            note_to_file=note_to_file,
        )
        # Returns {id, status} or resolved record.
        # No 'action' key — that is only on the blocker path.
        return await _chokepoint_or_submit(esc, terminal_state_is_the_bug)

    @mcp.tool()
    async def escalate_blocker(
        task_id: str,
        agent_role: str,
        category: str,
        summary: str,
        severity: str = 'blocking',
        detail: str = '',
        suggested_action: str = '',
        worktree: str | None = None,
        workflow_state: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        terminal_state_is_the_bug: bool = False,
        level: int = 0,
        project_root: str | None = None,
    ) -> dict[str, Any]:
        """Report a blocking problem. After calling this, follow the response's
        ``action``: on ``'terminate_cleanly'`` commit any in-progress work, log your
        iteration, and STOP — do NOT retry, the handler will resolve the issue and you
        will be re-invoked.  On ``'keep_driving'`` nothing is confirmed on disk, so do
        NOT stop: keep driving the task and re-file ONCE on your next iteration, then
        terminate cleanly regardless (see the Unpersisted response shape below for why
        the repeat is bounded at one).

        Categories: scope_violation, design_concern, cleanup_needed,
        dependency_discovered, risk_identified, infra_issue.  Any category must
        be a registered ``escalation.categories.EscalationCategory`` value; an
        unregistered one is rejected with an ``{'error': ...}`` response naming
        the closest registered values.

        *severity* defaults to ``'blocking'``.  Pass ``'critical'`` or ``'urgent'`` to
        create a born-at-L2 escalation (``models.BORN_AT_L2_SEVERITIES``) that
        bypasses the auto-watcher and routes directly to a human.
        Eval-lane filings (an eval fixture task id or an eval-worktree path, see
        ``shared/src/shared/eval_lane.py``) are filed already-resolved whatever
        the severity or *level*, and never reach L1/L2.

        *severity* must be one of ``models.KNOWN_SEVERITIES``
        (``'info'``, ``'blocking'``, ``'critical'``, ``'urgent'``).  Unknown values
        (including case variants such as ``'BLOCKING'`` or ``'CRITICAL'``) are
        rejected with an ``{'error': ...}`` response so misconfigured callers get
        immediate feedback rather than silently-misrouted escalations.

        *terminal_state_is_the_bug* — set True when the task being blocked is
        expected to be terminal (bypasses the auto-resolve chokepoint and submits
        normally).  It does not by itself change the returned ``action``, which
        follows the observed persist state like every other filing.

        *level* — the escalation ladder rung this filing is born at.  Defaults to
        ``0`` (agent → steward).  Pass ``level=1`` to file a level-1
        re-escalation (steward → escalation-watcher-auto): this is the steward's
        documented recourse when it cannot resolve an L0 itself, and it is the
        ONLY way an agent-side filing reaches the auto-watcher, which filters on
        level.  A level-1 record is also outside the workflow's level=0-scoped
        dismissal sweeps by construction, and ``escalation.pins`` routes any
        ``level != 0`` record to QUEUE_HANDOFF, so it pins the task independently
        of the filer's liveness.

        ``level=1`` is not restricted to any role — ``agent_role`` is
        caller-supplied and so cannot be enforced, and a hard reject would lose
        a steward re-escalation filed under an unexpected role string.  It is
        instead OBSERVED: a level=1 filing from a role that is neither
        ``'steward'`` nor a harness sentinel is logged at WARNING naming the
        role and task_id.  The record is still filed.

        Only ``{0, 1}`` are accepted — anything else (including ``2``) is
        rejected with an ``{'error': ...}`` response and NOTHING is submitted.
        Agents must not self-mint L2: the legitimate routes there are a
        born-at-L2 *severity* filed by a harness sentinel role, or
        ``promote_to_l2``.  Note that born-at-L2 severity takes precedence over
        this parameter — a sentinel-filed ``severity='critical'`` still lands at
        level 2 even when ``level=1`` is passed.

        *evidence* — optional list of structured raw-OBSERVATION entries, each a
        ``{observation, measured_at, ref}`` dict (e.g. the HEAD SHA at measurement,
        a ref listing, a rerun result, a raw exit code).  Stored and returned
        verbatim (no shape validation).  State OBSERVATIONS as fact — in
        ``summary``, ``detail`` and each ``evidence.observation`` record only what
        was measured, never an unverified cause.  Put any causal diagnosis on a
        clearly-marked hypothesis line (prefix ``Hypothesis:``), never asserted as
        fact.  A single observation is not sufficient to recommend a destructive
        intervention (a ref move / rewind) — re-run or re-measure first.

        Response shape always includes ``action`` and ``level`` (on EVERY
        branch, including the degraded one) plus:
        - Queued:        ``{id, status, level, action}``  where status='queued'
        - Deduped:       ``{id, status, parent_id, child_id, level, action}``
          (L2 escalations are never deduped — they always produce 'queued')
        - Auto-resolved: ``{id, status, resolution, resolved_by, level, action}``
        - Already resolved/dismissed at filing time (a concurrent resolver or
          sweep won the race): ``{id, status, resolution, resolved_by, level,
          action}`` with the record's REAL status.  Task 3236: the response
          reports observed post-write state, never write intent — a
          ``status='queued'`` reply means the record really was pending
          after the write.  ``level`` echoes the level actually persisted
          (falling back to the level written when a post-write re-read is
          unavailable), so a caller that passed ``level=1`` can confirm it
          landed without risking a ``KeyError`` on a degraded path.
          Callers needing the full record can call get_escalation(id).
        - Unpersisted (task 5368): ``{id, status: 'accepted_unpersisted',
          persist_check, level, action: 'keep_driving'}``.  The write was
          accepted but a post-write re-read could not confirm it, so NOTHING
          is guaranteed on disk for L1 or L2 to drain.  DO NOT terminate on
          this branch — that would remove the task from every recovery path
          in exchange for an escalation no handler will ever see.  Keep
          driving the blocked task, re-file ONCE on the next iteration, then
          terminate cleanly regardless — the repeat is NOT generally folded,
          so the retry has to be bounded here rather than by the dedupe gate.
          ``_submit_or_dedupe`` folds only the categories in this server's
          ``DedupeConfig`` (stock: ``('infra_issue',)``, 600s window), and a
          born-at-L2 severity bypasses dedupe altogether; on every other path
          a repeat mints a NEW record, and on that one a NEW page to the
          human.  Bounding at one retry is what stops a persistent re-read
          outage from minting one record per agent iteration.
          ``persist_check`` is
          ``'absent'`` (nothing for that id is on disk) or ``'unreadable'`` (a
          read was attempted and yielded no record — a torn write reads this
          way — so its state is unknown).  ``action`` is
          ``'terminate_cleanly'`` on every OTHER branch above.
        """
        if (refusal := await project_root_guard.check_off_loop(project_root)) is not None:
            return refusal
        if severity not in KNOWN_SEVERITIES:
            return {
                'error': (
                    f'invalid severity {severity!r}; '
                    f'expected one of {sorted(KNOWN_SEVERITIES)}'
                ),
            }
        try:
            require_registered_category(category)
        except UnregisteredEscalationCategory as exc:
            return {'error': str(exc)}
        # Task 3236: validate `level` BEFORE constructing the Escalation, using
        # the same {'error': ...} early-return shape as the severity guard above,
        # so a misconfigured caller gets immediate feedback instead of a
        # silently-misrouted escalation.  bool is an int subclass — reject it
        # explicitly so escalate_blocker(level=True) is not read as level=1.
        if isinstance(level, bool) or not isinstance(level, int) or level not in AGENT_FILABLE_LEVELS:
            return {
                'error': (
                    f'invalid level {level!r}; expected one of '
                    f'{sorted(AGENT_FILABLE_LEVELS)} (0 = agent→steward, '
                    '1 = steward re-escalation → escalation-watcher-auto). '
                    'Agents cannot self-mint level 2: file with a born-at-L2 '
                    "severity ('critical'/'urgent') from a harness sentinel role, "
                    'or use promote_to_l2.'
                ),
            }
        # Level=1 is not role-gated (see _warn_if_unexpected_l1_filer for why a
        # gate on caller-supplied agent_role would be both defeatable and
        # fail-dangerous); an unexpected filer is made observable instead.
        if level == 1:
            _warn_if_unexpected_l1_filer(agent_role, task_id, category)
        esc_id = await asyncio.to_thread(queue.make_id, task_id)
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role=agent_role,
            severity=severity,
            category=category,
            summary=summary,
            detail=detail,
            suggested_action=suggested_action,
            worktree=worktree,
            workflow_state=workflow_state,
            evidence=cast(list[EvidenceEntry], evidence or []),
            level=level,
        )
        result = await _chokepoint_or_submit(esc, terminal_state_is_the_bug)
        # The instruction must follow the observed state, not the intent to
        # file.  When persistence is unconfirmed there may be nothing on disk
        # for L1 or L2 to drain, so standing the filer down would strand its
        # task in silence (task 5368).
        action = (
            ACTION_KEEP_DRIVING
            if result.get('status') == STATUS_ACCEPTED_UNPERSISTED
            else ACTION_TERMINATE_CLEANLY
        )
        return {**result, 'action': action}

    # --- Handler-side tools ---

    def _attach_related_pending(
        payload: dict[str, Any], resolved: Escalation,
    ) -> dict[str, Any]:
        """Add ``resolve_issue``'s sideways census to *payload*, or leave it ABSENT.

        A census that cannot be computed must never fail the resolve that has
        already happened, and must never read as ``[]`` ("no pending twins"):
        on any failure the key stays absent, which is the contract's UNKNOWN —
        the same seam guard as the ``pins_recovery`` annotation in
        ``get_pending_escalations``.
        """
        try:
            payload['related_pending'] = related_pending(
                queue.get_pending(), resolved=resolved,
            )
        except Exception:
            logger.exception(
                'related_pending census failed after resolving %s; the response '
                'reports UNKNOWN (key absent)', resolved.id,
            )
        return payload

    @mcp.tool()
    def resolve_issue(
        escalation_id: str,
        resolution: str,
        action: str = 'resume',
        resolved_by: str | None = None,
        resolution_turns: int | None = None,
        resolution_class: str | None = None,
        granted_files: list[str] | None = None,
        acknowledge_declared_pins: list[str] | None = None,
        escalate_model: bool = False,
        recut: bool = False,
        terminate: Any = None,
        ruled_by_human: bool | None = None,
        project_root: str | None = None,
    ) -> dict[str, Any]:
        """Resolve or dismiss an escalation.

        ``action`` selects the resolution intent (default: ``'resume'``):

        +--------------+------------+----------------------------+------------------------+
        | action       | record     | live-workflow effect       | task-status effect     |
        +==============+============+============================+========================+
        | resume       | resolved   | resume from pause point;   | stays in-progress      |
        |              |            | resolution text injected   |                        |
        |              |            | into agent briefing (L0    |                        |
        |              |            | path only)                 |                        |
        +--------------+------------+----------------------------+------------------------+
        | restart      | resolved   | workflow killed, task re-  | reset to pending       |
        |              |            | pended; branch, worktree   |                        |
        |              |            | and plan are REUSED, and a |                        |
        |              |            | recent plan may skip the   |                        |
        |              |            | architect (Lever B); pass  |                        |
        |              |            | recut=True to re-cut       |                        |
        +--------------+------------+----------------------------+------------------------+
        | park         | kept OPEN  | workflow killed; task      | → blocked (held under  |
        |              | at L2      | blocked-on-human; no re-   | open L2 escalation)    |
        |              |            | dispatch while open        |                        |
        +--------------+------------+----------------------------+------------------------+
        | abandon      | dismissed  | task cancelled outright    | cancelled              |
        +--------------+------------+----------------------------+------------------------+
        | close_only   | dismissed  | escalation closed with no  | unchanged              |
        |              |            | workflow effect            |                        |
        +--------------+------------+----------------------------+------------------------+

        A ``park`` on an info-severity target is refused with code
        ``park_on_info`` and the record is not touched (see Gate precedence).

        ``recut`` (task 5516) qualifies ``action='restart'`` only; any other
        pairing (``escalation.models.recut_action_conflict``) is refused with
        code ``recut_requires_restart`` and no record change.  With
        ``recut=True`` the next dispatch parks the branch as
        ``task/<id>-<stamp>``, quarantines the worktree (uncommitted files
        survive there) and moves ``.task-meta`` aside, deleting nothing; it then
        cuts fresh from current main and plans fresh with the architect, via
        the task-3154 re-cut ruling gate
        (``orchestrator/src/orchestrator/recut_ruling.py``).  Use it when the
        plan or branch itself is in question; a plain restart keeps committed
        branch work.  The archived record carries ``recut``.

        **Policy-table identities** (task 8422).  The executor
        (``authority.EXECUTOR_IDENTITY``) must pass ``resolution_class`` and
        act under a fresh claim on a live class whose evidence the resolution
        quotes (``escalation/src/escalation/authority.py::executor_refusal``,
        the reason behind ``executor_policy_class``); otherwise it gets
        ``level_forbidden`` with a ``policy_refusal`` code.  The coordinator
        (``authority.COORDINATOR_IDENTITY``) gets ``claimed_by_executor`` on a
        record carrying a fresh executor claim.  Both answers are shaped by
        ``escalation/src/escalation/policy_gate.py::identity_resolve_refusal``.
        Both gates judge a SNAPSHOT: the record as read before the per-id
        lock, and the class switches as read before ``queue.resolve`` takes
        it.  A claim landing, or a class leaving live, inside that window is
        not seen, so the executor/coordinator disjointness is advisory, not
        strict.  Making it strict means re-checking under
        ``escalation_id_lock`` inside ``queue.resolve``, as
        ``EscalationQueue.claim_policy_class``'s *refuse* callback does.

        **Resolution text** reaches the agent only on the L0 live-resume path
        (``action='resume'``).  For all other actions the text is stored on the
        record for audit purposes but is not injected into any agent briefing.

        **Legacy mapping** (D10): callers that resolve without ``resolution_action``
        (i.e. records where ``resolution_action`` is ``None`` after the fact) are
        interpreted as follows — ``dismiss=False`` (old ``terminate=False``) maps
        to ``resume``; ``dismiss=True`` (old ``terminate=True``) maps to
        ``close_only``.

        ``terminate`` has been removed.  Passing any value raises a migration error
        naming the five replacement actions.

        ``resolved_by`` attributes the resolver (e.g. ``"steward"``, ``"interactive"``).
        ``resolution_turns`` records how many conversation turns resolution took.

        ``granted_files`` (task 2505): an optional structured scope-expansion
        grant — a list of file-level, project-relative paths — consumed only
        on the ``action='resume'`` orchestrator path (it widens
        ``plan.files``/``metadata.files`` there). Distinct from
        ``resolution``, which stays free-text human-readable rationale. Omit
        it to leave the record's ``granted_files`` at its existing value
        (``[]`` for a fresh record).

        Every success return carries ``granted_files_delivery``, one of
        ``escalation.grant_delivery.GrantDelivery``, plus a
        ``granted_files_delivery_reason`` only when there is a shortfall to
        explain (task 5650).  Like ``late_resolution_captured`` the key is
        always present, so index it.  ``scheduled`` means ROUTED, not landed:
        delivery is asynchronous, and a shortfall found there is appended to
        the record's ``resolution`` under
        ``escalation.grant_delivery.GRANT_NOT_DELIVERED_MARKER``.  ``park``
        returns before the record is resolved, so it DISCARDS a grant and says
        so; a resolve against an already-closed record records nothing.

        ``resolution_class`` optionally stamps an explicit
        ``'benign'``/``'actionable'`` classification
        (escalation-lifecycle-dashboard-prd.md Contract Seam 1). Validated
        against ``escalation.models.RESOLUTION_CLASSES`` before any gate runs
        or the record is touched; an unrecognised value returns
        ``{'error': ..., 'code': 'invalid_resolution_class'}`` with NO record
        change. A class that conflicts with the record's ``note_to_file``
        flag (``escalation.models.note_to_file_class_conflict``) returns the
        same code, also with no record change. Written only at resolution —
        never author-supplied otherwise. Not forwarded to the ``park`` action
        (the record stays open at L2, unclassified until eventually resolved).
        A level-2 close with neither this class nor a non-null resolver default
        returns ``{'error': ..., 'code': 'resolution_class_required'}`` and
        changes nothing (plans/instruments-honesty-prd.md decision 8).

        ``ruled_by_human`` is the caller's assertion that a human ruled on THIS
        record or its sitting docket item and the ``resolution`` text cites
        that ruling (plans/instruments-honesty-prd.md decision 9). It is stamped
        on the record and inherited by every cascade member, and not forwarded
        to ``park``. An identity in ``authority.RULED_BY_HUMAN_FORBIDDEN`` (the
        executor, the auto-watcher) asserting True gets
        ``ruled_by_human_forbidden``. Header-less callers are trusted, as for
        ``resolved_by``; the decision-stream audit checks their assertions.

        *project_root* — optional. When given, it must name the project root
        this store serves; otherwise the call returns ``{'error': ...}``
        naming both stores (or naming the reconciliation store), and nothing
        is read or changed. Omitted or ``''``, the call is unchanged. The rule
        is ``escalation.project_root_guard::ProjectRootGuard``'s.

        **A resolve on an ALREADY-AUTO-DISMISSED record does NOT take effect**
        (task 4495).  ``queue.resolve``'s status check is an atomic
        check-and-set, so if an automated sweep (the W9-δ steward auto-dismiss,
        the orphan reaper, the revalidation sweep) closed the record microseconds
        before this call arrived, that close WINS: ``status`` / ``resolution`` /
        ``resolved_at`` / ``resolved_by`` are left exactly as the sweep left them,
        because downstream waiters have already consumed them.  Your text is not
        discarded, though — it is appended to the record's ``late_resolutions``,
        and a ``'benign'`` stamp the sweep DERIVED is corrected (see
        ``escalation.classify.default_resolution_class_for_resolver``).

        Read ``late_resolution_captured`` in the returned dict rather than
        assuming a non-error return means the resolution took effect: the
        returned record looks identically healthy on both paths.  The key is
        always present (``False`` on the ordinary applied path); a
        ``late_resolution_reason`` string naming the sweep that won is added only
        when it is ``True``.  Note the compact projection
        ``_COMPACT_ESCALATION_FIELDS`` is a fixed ALLOWLIST and is deliberately
        NOT widened by any of this — ``late_resolutions`` is forensic detail for
        a full-record read, not triage-facing.

        **Sideways census (``related_pending``)** (task 4886).  Both success
        returns — ``park`` and resolve/dismiss — carry ``related_pending``: the
        PENDING records that may carry the same question, one entry per record
        (shape: ``escalation/related_pending.py::RelatedPendingEntry``) — another
        record on the same task, or a pending L2 sharing a member with this
        record or clustering it.  REPORT-ONLY: nothing is closed or changed;
        disposing of each twin is the caller's call.  PENDING-ONLY, so ``[]``
        means "no pending twins".  Computed AFTER the mutation, so this record's
        own cascade-closed members are not listed.  The key is ABSENT when the
        census could not be computed — absent means UNKNOWN, never "none".
        Error returns carry no census: they changed nothing.

        ``escalate_model`` (task μ, adaptive-routing trigger 3): when True and
        the action leads to a *next dispatch* (``resume`` / ``restart``), the
        resolver best-effort pre-increments the task's
        ``metadata.routing.routing_tier`` via
        ``harness.pre_increment_routing_tier(rec.task_id)``, so that the next
        dispatch routes its executor one ladder rung stronger (the
        ``retry-tier-up`` policy rule fires at ``routing_tier >= 1``). It is a
        soft telemetry hint: the write is delegated to the harness (which owns
        the metadata write path and the event loop) and wrapped in try/except
        so it can never fail the resolve. NOT applied on the ``park``
        early-return branch (park keeps the task blocked with no re-dispatch)
        nor for the dismiss actions (``abandon`` / ``close_only`` — no next
        dispatch). Degrades to a no-op when no harness is wired.

        **Table B** (``escalation.action_effects``) is the single authority for
        action legality, consulted BEFORE any record mutation:

        - ``resume``     -> target_status ``pending``,        disposition ``resume_from_pause``
        - ``restart``    -> target_status ``pending``,        disposition ``restart_from_scratch``
        - ``park``       -> target_status ``blocked``,        disposition ``park_kill_block_keep_l2_open``
        - ``abandon``    -> target_status ``cancelled``,      disposition ``abandon_kill_cancel``
        - ``close_only`` -> target_status ``None`` (no-op),   disposition ``no_effect``

        An ``(action, level, category)`` with no defined ``TaskEffect`` — today,
        any ``action`` outside the five above — is rejected loudly:
        ``{'error': ..., 'code': 'illegal_transition'}``, with NO record change.
        Level and category never narrow legality today (see the
        ``escalation.action_effects`` module docstring for the archive
        verification behind this).

        **Gate precedence**, in order: the ``project_root`` guard (a bare
        ``{'error': ...}`` with no ``code`` key, the same shape as the sibling
        tools' refusal) → the argument-validation refusals
        (``invalid_resolution_class``, ``recut_requires_restart``) → the
        connection-capability gate
        (``bad_capability_header`` / ``level_forbidden``) → the policy-table
        identity gate (``ruled_by_human_forbidden`` /
        ``resolution_class_required`` / ``policy_state_unreadable`` /
        ``level_forbidden`` / ``claimed_by_executor``) → this Table B
        legality gate (``illegal_transition``) → the park-on-info gate
        (``park_on_info``, via ``_park_on_info_refusal``; ``park`` only, on an
        info-severity target, because an info record never pins its task,
        pins.py link 1) → park's early return → the declared-pin gate
        (``declared_pin_refused``) → the level-2 class refusal
        (``resolution_class_required``), raised inside ``queue.resolve``. A
        caller failing several gates receives the earliest one's error. None of these gates mutates the record, so the
        ordering is an error-reporting precedence only, not a correctness
        difference.

        **Declared-pin gate** (task 4377).  A record carrying
        ``pin_declared_by`` has something OUTSIDE the escalation store relying
        on it staying OPEN — a deviation notice, an operator gate.  That
        matters because an open escalation is a PRESERVATION MECHANISM for its
        subject task: ``orchestrator/task_ground_truth.py::_RECOVERY`` has no
        row for the pinned shape, so it falls through to
        ``RecoveryAction.LEAVE`` and the row survives; closing the record flips
        ``has_open_escalation`` and the same shape recovers to
        REVERT_TO_PENDING.  So closing a marked record is a state-changing act
        on its subject task even under ``action='close_only'``.

        Any such close is refused with
        ``{'error': ..., 'code': 'declared_pin_refused', 'declared_pins':
        [{escalation_id, declared_by, reason}, ...]}`` — structured as well as
        prose, per INV-2, so a caller never has to parse the message to recover
        a fact the emitter held in a variable.  The predicate is
        ``escalation/declared_pins.py::blocking_pin_declarations``.

        The check covers the TARGET **and EVERY MEMBER** of an L2 cluster.
        Both halves are load-bearing.  ``queue.resolve`` archives the head
        BEFORE it cascades, so a per-member check inside the cascade could only
        ever half-close a cluster — head archived, members still pending —
        which is why this is a PRE-FLIGHT here rather than a refusal down
        there.  And the bulk close of a homogeneous cluster is precisely the
        operation that hides a member serving double duty as a pin: on
        2026-08-08 all eleven members of esc-3237-5 were indistinguishable by
        id, level, category, severity, agent_role and summary, and the sole
        marker on esc-3371-2 lived in prose nothing linked from.  A member
        ``queue.get`` cannot return is treated as unmarked and skipped, matching
        the cascade's existing best-effort contract (see the in-code note for
        the named limitation).

        Only records this resolve could ACTUALLY CLOSE are considered — the
        target and each member are both filtered to ``status == 'pending'``.
        An already-closed record's pin cannot be spent again (``queue.resolve``
        no-ops on a non-pending record, and its cascade no-ops over an
        already-archived member), so refusing on one would name a record the
        close could not touch and would re-block an operator who already spent
        that pin deliberately.  A spurious refusal is the thing that teaches a
        rotation to acknowledge reflexively.

        ``acknowledge_declared_pins`` is the deliberate override.  It must NAME
        each escalation id whose declared pin is being spent — a list, not a
        boolean, because a boolean is one keystroke and is exactly what a
        rotation working through a homogeneous cluster would set reflexively to
        make an unexpected error go away, reproducing the incident with an extra
        parameter.  A PARTIAL acknowledgement still refuses and reports only the
        remainder, which is the property that stops a bulk closer from waving a
        whole cluster through on the one id the error happened to mention first.
        Naming an id that is not blocked is a harmless no-op.

        This acknowledgement is the ONLY release valve: this task ships no
        un-declare verb, deliberately — withdrawal then happens at the moment of
        the close, named in the resolution, by the party actually spending the
        pin, rather than as a separate untraceable write that leaves the record
        looking as though it was never protected.  A caller reaching for it
        should first go READ what ``pin_declared_by`` names and consult it, not
        silence it.

        No extra logging is needed here: ``queue.resolve`` emits one WARNING per
        pin actually spent — for the head and, via its cascade recursion, for
        every marked member — so an acknowledged close is loud in the log even
        though it is permitted.

        COVERS every action EXCEPT ``park``: ``resume``, ``restart``,
        ``abandon`` and ``close_only`` all run ``queue.resolve()`` and archive
        the record, flipping the boolean identically — a ``resume`` would spend
        a pin just as completely as the ``close_only`` cascade that spent the
        mu-gate specimen on 2026-08-08, and would additionally re-dispatch the
        very task the pin preserves.  ``park`` keeps ``status='pending'`` and
        never archives, so it cannot spend a pin; the exemption is encoded
        POSITIONALLY (the gate sits after park's early return) so it cannot be
        got wrong by a later edit.

        In the **Gate precedence** ordering this gate runs LAST: after the
        capability, Table B and park-on-info gates, so a caller failing several
        gates learns about the capability and legality problems first.  None
        of them mutates the record, so the ordering is an error-reporting
        precedence only.

        NOTE: resolve_issue itself writes no task status — this call changes
        only the escalation record. The orchestrator harness applies the
        ``target_status`` values above. Table B's consumers are listed in the
        ``escalation/src/escalation/action_effects.py`` module docstring. A
        ``resume`` of a held deterministic pure gate is run by the harness
        inline, which closes it or re-holds it, instead of being re-pended, see
        ``orchestrator/src/orchestrator/harness.py::Harness._run_held_pure_gate_inline``.
        """
        if (refusal := project_root_guard.check(project_root)) is not None:
            return refusal
        if terminate is not None:
            return {
                'error': (
                    "'terminate' was removed; state your intent: "
                    "action='resume'|'restart'|'park'|'abandon'|'close_only' "
                    "— see resolve_issue docstring."
                )
            }

        # resolution_class validation (escalation-lifecycle-dashboard-prd.md
        # Contract Seam 1) — checked before any gate, read, or mutation, so an
        # invalid value leaves the record fully untouched (INV-1 nothing-
        # persisted-on-rejection).
        if resolution_class is not None and resolution_class not in RESOLUTION_CLASSES:
            return {
                'error': (
                    f'invalid resolution_class {resolution_class!r}; expected '
                    f'one of {sorted(RESOLUTION_CLASSES)}'
                ),
                'code': 'invalid_resolution_class',
            }
        if (conflict := recut_action_conflict(action, recut)) is not None:
            return {'error': conflict, 'code': 'recut_requires_restart'}

        # Connection-capability gate (escalation-connection-capability-guard-prd.md,
        # task alpha; identity-derived ceiling extension per
        # plans/task-status-authority-prd.md contract C8 / decision D7).
        # get_http_headers() returns {} outside an ASGI request context
        # (in-process tool.fn() calls, stdio transport), so this gate is a no-op for
        # those callers — default-open is preserved byte-for-byte.
        headers = get_http_headers()
        levels_raw = headers.get(_LEVELS_HEADER)
        parsed: set[int] | None = None
        if levels_raw is not None:
            try:
                parsed = _parse_levels(levels_raw)
            except ValueError:
                return {
                    'error': (
                        f'unparseable X-Escalation-Levels header {levels_raw!r}; '
                        'expected comma-separated non-negative ints'
                    ),
                    'code': 'bad_capability_header',
                }
        identity = headers.get(_IDENTITY_HEADER)

        # Single record lookup reused by the capability gate below and the Table
        # B and declared-pin gates further down. queue.get() reads from disk,
        # so identity-mapped callers previously paid for two reads per resolve
        # (once for the ceiling check, again for Table B); one fetch is now
        # shared by the gates (efficiency note, PRD C8/D7 review). `rec` is a
        # read-only GATING snapshot: no write uses it, because every write goes
        # through a queue method that re-reads under `escalation_id_lock`.
        rec = queue.get(escalation_id)
        if rec is None:
            return {'error': f'Escalation {escalation_id} not found'}
        if resolution_class is not None and (
            conflict := note_to_file_class_conflict(rec, resolution_class)
        ):
            return {'error': conflict, 'code': 'invalid_resolution_class'}

        # D7 effective ceiling: an identity mapped in ROLE_LEVEL_ALLOWLIST is
        # AUTHORITATIVE — a present X-Escalation-Levels header may only
        # NARROW within that role ceiling (set intersection), never widen
        # past it, and dropping the header entirely still leaves the bare
        # role ceiling in force. An identity absent from
        # ROLE_LEVEL_ALLOWLIST (or no identity at all) falls back to the
        # pre-existing 2041 header-opt-in behaviour: `parsed` if a header
        # was sent, else None — unrestricted (the esc-2087-2 human-channel
        # guarantee; header-less callers are never default-denied).
        role_ceiling = ROLE_LEVEL_ALLOWLIST.get(identity) if identity is not None else None
        if role_ceiling is not None:
            effective = (role_ceiling & parsed) if parsed is not None else role_ceiling
        else:
            effective = parsed

        # Task 2630: narrow above-ceiling close_only carve-out for the
        # auto-watcher identity at L2 — only consulted here, where the role
        # ceiling would otherwise deny the call. l2_auto_close_class re-gates
        # on identity==watcher/level==2/action=='close_only' internally, so a
        # header-less connection (identity is None), any other identity, or
        # any level/action outside that narrow triple returns None
        # immediately, making the combined condition below equivalent to the
        # pre-2630 `effective is not None and rec.level not in effective`
        # check — byte-for-byte unaffected. A returned class name means an
        # allowlisted class matched AND its required structural evidence was
        # present in `resolution`; in that case the condition is False and we
        # fall through, letting the existing identity->resolved_by stamp,
        # Table B gate, and close path below handle the rest.
        if (
            effective is not None
            and rec.level not in effective
            and l2_auto_close_class(
                identity=identity,
                level=rec.level,
                action=action,
                category=rec.category,
                agent_role=rec.agent_role,
                resolution=resolution,
            )
            is None
        ):
            return {
                'error': (
                    f'connection not permitted to change level-{rec.level} '
                    'escalations'
                ),
                'code': 'level_forbidden',
            }
        if (refusal := identity_resolve_refusal(
            identity, rec, action=action, resolution=resolution,
            resolution_class=resolution_class, ruled_by_human=ruled_by_human,
            queue_dir=queue.queue_dir, queue_kind=queue_kind, now=datetime.now(UTC),
        )) is not None:
            return refusal
        if identity is not None:
            # Server-attributed identity overrides the tool arg for both the
            # park stamp (below) and the resolve call further down — a caller
            # cannot spoof resolved_by once the connection asserts an identity.
            resolved_by = identity

        # Table B legality gate (plans/task-status-authority-prd.md contract C5,
        # decisions D1/D2) — the SINGLE authority for resolve_issue action
        # legality, consulted BEFORE any record mutation. Replaces the old bare
        # `action not in RESOLVE_ACTIONS` check: an unrecognised action now
        # returns a typed error (mirroring the capability gate above) instead
        # of an untyped one; no record is changed either way.
        #
        # Precedence note: this gate runs AFTER the connection-capability gate
        # above, so a caller that fails BOTH gates (a forbidden/unparseable
        # capability header AND an illegal action) sees 'bad_capability_header'
        # / 'level_forbidden', not 'illegal_transition'. Neither gate mutates
        # the record, so this is an error-reporting precedence only — see the
        # "Gate precedence" note in the resolve_issue docstring. `rec` is the
        # gating snapshot fetched above (shared with the capability gate).
        effect = effect_for(action, rec.level, rec.category)
        if effect is None:
            return {
                'error': (
                    f'illegal resolution: no TaskEffect for (action={action!r}, '
                    f'level={rec.level}, category={rec.category!r}); expected '
                    f'action in {list(RESOLVE_ACTIONS)}'
                ),
                'code': 'illegal_transition',
            }

        if action == 'park':
            if (refusal := _park_on_info_refusal(rec)) is not None:
                return refusal
            # Version-a: park keeps the escalation open at L2.
            # queue.park() handles all stamping (level=2, resolution_action='park',
            # resolution text) and fires the resolve callback for teardown WITHOUT
            # archiving the record.  park() owns the full write, as resolve() does.
            esc = queue.park(
                escalation_id, resolution,
                resolved_by=resolved_by, resolution_turns=resolution_turns,
            )
            if esc is None:
                return {'error': f'Escalation {escalation_id} not found'}
            payload = _stamp_grant_delivery(
                esc.to_dict(), harness=harness, task_id=rec.task_id,
                granted_files=granted_files,
                workflow_disposition=effect.workflow_disposition, applied=True,
            )
            return _attach_related_pending(payload, esc)

        # DECLARED-PIN GATE (task 4377) — see the "Declared-pin gate" section of
        # this docstring.  Its POSITION is load-bearing in two ways.  It sits
        # AFTER the `park` early-return above, so park is structurally exempt
        # with no `action != 'park'` condition that a later edit could get wrong
        # — park keeps the record OPEN and never archives it, so it cannot spend
        # a pin.  And it sits BEFORE queue.resolve, so a refusal persists
        # nothing (INV-1), exactly as the capability and Table B gates do.
        #
        # Classifies the TARGET plus EVERY member of an L2 cluster, because the
        # BULK CLOSE of a homogeneous cluster is precisely the operation that
        # hides a member serving double duty as a pin.  A member `queue.get`
        # cannot return is treated as UNMARKED and skipped, deliberately
        # matching queue.resolve's best-effort cascade contract (pinned by
        # test_queue.py::TestResolveCascade::test_cascade_to_nonexistent_member_
        # is_best_effort): a record that does not exist cannot carry a marker,
        # and refusing a whole resolve on a dangling member id would break
        # behaviour the cascade tests already pin.  NAMED LIMITATION: queue.get
        # collapses "absent" and "unparseable" into None, so a CORRUPT member
        # file reads as unmarked — the opposite fail-direction from
        # escalation/pins.py (records=None => store_unavailable).  Distinguishing
        # them would require changing queue.get's return contract; out of scope.
        #
        # COST, considered: one queue.get per member on a resolve.  A resolve is
        # a rare, human/watcher-driven operation and `get` memoises its archive
        # listing, so this is not an unconsidered N+1.
        #
        # Only records this resolve could ACTUALLY CLOSE are candidates, hence
        # the `status == 'pending'` filter on both the target and each member.
        # An already-closed record's pin cannot be spent again: queue.resolve
        # early-returns as a no-op on `status != 'pending'`, and its cascade
        # no-ops over an already-archived member the same way.  Refusing on one
        # would be a pure false positive that names a record the close could not
        # touch — and, worse, it would force an operator who ALREADY spent that
        # pin deliberately (naming it in acknowledge_declared_pins on the close
        # that archived it) to re-acknowledge it on every subsequent operation
        # on the cluster.  That erodes exactly the signal this gate exists to
        # make trustworthy: a rotation that learns the refusal is routinely
        # spurious starts acknowledging reflexively, which is the failure mode
        # acknowledge_declared_pins-as-a-list was shaped to prevent.  The target
        # needs the filter for the same reason a member does — queue.get falls
        # back to the ARCHIVE, so `rec` itself may already be closed.
        candidates = [rec] if rec.status == 'pending' else []
        for member_id in rec.members:
            member = queue.get(member_id)
            if member is not None and member.status == 'pending':
                candidates.append(member)
        blocked = blocking_pin_declarations(
            candidates, acknowledged=acknowledge_declared_pins or (),
        )
        if blocked:
            return {
                'error': format_refusal(blocked),
                'code': 'declared_pin_refused',
                'declared_pins': [
                    {
                        'escalation_id': d.escalation_id,
                        'declared_by': list(d.declared_by),
                        'reason': d.reason,
                    }
                    for d in blocked
                ],
            }

        dismiss = action in _DISMISS_ACTIONS
        resolve_outcome = blank_resolve_outcome()
        try:
            esc = queue.resolve(
                escalation_id, resolution, dismiss=dismiss,
                resolved_by=resolved_by, resolution_turns=resolution_turns,
                resolution_class=resolution_class,
                granted_files=granted_files,
                resolution_action=action,
                recut=recut,
                outcome=resolve_outcome,
                ruled_by_human=ruled_by_human,
            )
        except ResolutionClassRequired as exc:
            return {'error': str(exc), 'code': exc.code}
        if esc is None:
            return {'error': f'Escalation {escalation_id} not found'}

        # escalate_model (task μ, adaptive-routing trigger 3): after a
        # SUCCESSFUL resolve of a next-dispatch action (resume/restart),
        # best-effort pre-increment the task's routing tier so its next
        # dispatch routes one ladder rung stronger (retry-tier-up rule).
        # Delegated to the harness — which owns the metadata write path and
        # the event loop — and guarded via getattr so a None/stub harness
        # degrades gracefully; wrapped in try/except so a telemetry hiccup can
        # never fail the resolve. Park returns early above (no bump); the
        # dismiss actions (abandon/close_only) fall through this guard (no
        # next dispatch to consume the bump).
        if escalate_model and action in ('resume', 'restart') and harness is not None:
            bump = getattr(harness, 'pre_increment_routing_tier', None)
            if callable(bump):
                try:
                    bump(rec.task_id)
                except Exception as _e:  # best-effort telemetry
                    logger.warning(
                        'escalate_model tier bump failed for task %s '
                        '(non-fatal): %s',
                        rec.task_id, _e,
                    )
        # Tell the caller whether its text APPLIED or was merely CAPTURED — the
        # returned record looks identically healthy either way (task 4495).  The
        # flag is always present so a caller can index it rather than `.get()` a
        # default that would read a typo'd key as "fine"; the human-readable
        # reason is added only when there is something to explain.
        payload = esc.to_dict()
        payload['late_resolution_captured'] = resolve_outcome['late_resolution_captured']
        if resolve_outcome['late_resolution_captured']:
            corrected = resolve_outcome['resolution_class_corrected']
            payload['late_resolution_reason'] = (
                f'Escalation {escalation_id} was ALREADY {resolve_outcome["prior_status"]} '
                f'by {resolve_outcome["prior_resolved_by"]!r} when this call arrived, so '
                'its terminal state (status/resolution/resolved_at/resolved_by) was NOT '
                'changed. Your resolution text was preserved on the record in '
                '`late_resolutions` rather than discarded'
                + (
                    f', and resolution_class was corrected to {corrected!r}.'
                    if corrected else '.'
                )
            )
        _stamp_grant_delivery(
            payload, harness=harness, task_id=rec.task_id,
            granted_files=granted_files,
            workflow_disposition=effect.workflow_disposition,
            applied=resolve_outcome['applied'],
        )
        return _attach_related_pending(payload, esc)

    @mcp.tool()
    async def get_pending_escalations(
        task_id: str | None = None,
        level: int | None = None,
        compact: bool = False,
        project_root: str | None = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """List all pending escalations, optionally filtered by task ID and/or level.

        *level* — when set, returns only escalations at the given escalation level:
          0 = L0 (agent→steward), 1 = L1 (steward/workflow→auto-watcher),
          2 = L2 (auto-watcher→human).
        When omitted, all pending escalations are returned regardless of level.

        *task_id* — when set, restricts the search to escalations for that task.
        Both filters can be combined.  NOTE: this lookup is PENDING-ONLY by
        design (it never scans the resolved/dismissed archive).  To ask "did
        ANY escalation ever exist for this task", use ``get_task_escalations``
        instead — an empty result here is not evidence of absence.

        *compact* — when True, each returned dict is projected to the
        triage-relevant field subset, plus this tool's computed
        ``pins_recovery`` (below).  The authoritative list is
        :data:`_COMPACT_ESCALATION_FIELDS` — read it there rather than trusting
        a prose copy, which is how this paragraph drifted before.  What is
        DROPPED: the heavy free-text/cluster fields ``detail``, ``options``,
        ``train_state``, ``workflow_state``, ``worktree`` and ``dedupe_*``, plus
        ``amendments``.  ``detail`` is the unbounded free-text field compact mode
        exists to keep out of a long-running watcher's context.

        Two L2-cluster fields ARE returned, because they are load-bearing for
        triage (task 3997) and short in practice — though NOT bounded in
        principle; see the comment above :data:`_COMPACT_ESCALATION_FIELDS`:
        ``root_cause``,
        the one-line dedup key ``promote_to_l2`` folds on, and ``member_ids``,
        the PROJECTION of the record's ``members`` list under a contract name
        (the raw ``members`` key stays dropped).  Together they make a drain
        SELF-SUFFICIENT: a rotating watcher rebuilds ``already_promoted`` as
        {root_cause of the pending L2s} u {their member_ids} across the returned
        rows, with NO session memory — previously that set could only be carried
        forward in-session, so a rotation re-promoted clusters it had already
        promoted.  Since task 3998 the SERVER matches root causes on their
        CANONICAL form, so a client-side rebuild should compare
        ``escalation.canonical.canonical_root_cause(row['root_cause'])`` rather
        than raw strings.  Comparing raw creates no duplicate L2 (the server
        folds a re-promoted near-duplicate, answering ``status:'updated'``) but
        it is NOT free: the fold records the new spelling as an amendment and
        ``root_cause_variants`` entry and bumps ``updated_at``, which
        invalidates triage-acks on that L2 (updated_at > triaged_at) and
        advances the over-fold variant count that can trigger an over-fold
        report.

        Use this from a long-running watcher to keep context small as the
        pending pile grows; fetch the full record for a specific id via
        ``get_escalation`` only when you are about to act on it.  Default False
        preserves the full-dict shape for existing callers.

        *pins_recovery* — each returned dict carries a computed
        ``pins_recovery`` list: ``[task_id]`` when THIS record is what stops
        that task from being recovered/redispatched, else ``[]``.  It is the
        conjunction of four things (spec S8): the task is ``in-progress`` or
        ``blocked`` (there is something to recover), no live claimant holds it
        (it is stranded, not running), the record lands in
        :attr:`~escalation.pins.PinReport.queue_handoff` (so an info record and
        a dead L0 do NOT pin — derived from the classifier, never from
        ``bool(open_escalations)``), and the task's status could be read.

        The key is **OMITTED entirely** — never emitted as ``[]`` — when the
        annotation cannot be computed: no harness/scheduler wired in, the
        status read failed or raised, or that record's task is missing from
        the status map.  A false ``[]`` reads as "nothing pins this task",
        which is the exact collapse (esc-3163) that
        :attr:`~escalation.pins.PinReport.store_unavailable` exists to
        prevent, so callers must treat an absent key as UNKNOWN and render
        nothing rather than "not pinning".
        """
        if (refusal := await project_root_guard.check_off_loop(project_root)) is not None:
            return refusal
        # Read the pending set ONCE, unfiltered, and narrow it in memory.  The
        # `level` filter is applied here rather than pushed into the queue
        # because `_annotate_pins_recovery` needs the UNFILTERED set to classify
        # each record against its task's whole open set (a filtered VIEW must
        # not become a filtered CLASSIFICATION).  Reading with `level=` and then
        # re-reading per task to recover what was just discarded is what made
        # this O(T) full-directory scans.
        #
        # That ONE scan runs off the loop, because the loop is not ours: this
        # server has no process of its own — `harness.py::_start_escalation_server`
        # runs it under `asyncio.create_task` on the ORCHESTRATOR's loop — so an
        # inline scan stalls the scheduler and merge worker, not a dedicated
        # server.  Measured 13.12 ms median / 30.92 ms p95 (40 warm reps, live
        # root), and DIRENT-dominated: 9,461 entries served 41 records.  That
        # population tracks LIFETIME escalation count via the record-lock
        # sidecars retained for archived records, not the pending set, so it only
        # grows.  Safe because this path is read-only, has no in-process caller,
        # and `_annotate_pins_recovery` already awaits `scheduler.get_statuses`
        # between this scan and the response — the yield point moves, it is not
        # introduced.
        #
        # It lands in asyncio's process-wide DEFAULT executor, shared with every
        # other `asyncio.to_thread` caller in this process — merge-lane flock
        # acquires park a worker there for up to 300 s
        # (`git_ops.py::_acquire_lane_flock_off_thread`).  Acceptable here and
        # deliberately not given its own pool: the path is read-only, ~13 ms,
        # called at dashboard-poll rate, and nothing depends on WHEN it finishes
        # — only that the loop is free meanwhile.  Wanting a latency FLOOR for
        # the dashboard/watcher path is what would justify the
        # `verify.py::_admission_executor` precedent, and that is a follow-up.
        #
        # BOUNDARY, so the rest does not read as an oversight: the plain-`def`
        # tools here (`get_task_escalations` and friends) need nothing — FastMCP
        # threadpools sync tool functions (`FunctionTool.run` ->
        # `call_sync_fn_in_threadpool`), so only `async def` tools run inline.
        # The WRITE paths' scans hop too since task 5648 — `escalate_info` /
        # `escalate_blocker` via `dedupe.submit_or_dedupe_off_loop`,
        # `promote_to_l2` via its own combined read, and `queue.make_id`'s
        # recovery scan at all five minting sites.  What remains inline there is
        # the flock'd WRITES (`submit`, `submit_resolved`, `attach_dedupe_child`,
        # `add_members_to_l2`), which carry no scan; why they must stay is
        # stated beside `dedupe.submit_or_dedupe_off_loop` rather than here.
        def read_pending():
            if task_id:
                return queue.get_by_task(task_id, status='pending')
            return queue.get_pending()

        all_pending = await asyncio.to_thread(read_pending)
        escalations = (
            all_pending if level is None
            else [e for e in all_pending if e.level == level]
        )

        dicts = [e.to_dict() for e in escalations]
        try:
            await _annotate_pins_recovery(
                harness, escalations, dicts, level=level, all_pending=all_pending,
            )
        except Exception:
            # THE seam guard.  `harness` is duck-typed Any because this package
            # deliberately does not import orchestrator, so the annotation can
            # never fully trust its contract.  Stating "an annotation must never
            # fail the tool" once, here, makes it true BY CONSTRUCTION for every
            # line inside _annotate_pins_recovery — including ones added later —
            # instead of by enumerating which calls someone guessed might throw.
            # Records already stamped keep their value; the rest keep the key
            # ABSENT, which is the contract's UNKNOWN, never a false [].
            # logger.exception (not .debug) so a real seam violation yields a
            # traceback rather than a one-line repr.
            logger.exception(
                'pins_recovery annotation failed for %d pending record(s); '
                'unstamped records report UNKNOWN (key absent)', len(dicts),
            )
        if compact:
            # _compact_escalation OMITS absent keys because pins_recovery is
            # deliberately absent when unknown — projecting it unconditionally
            # would KeyError on exactly the degraded path the omission contract
            # exists for.  The same helper also owns the members -> member_ids
            # rename, so both compact tools share one projection (task 3997).
            return [_compact_escalation(d, _COMPACT_PENDING_FIELDS) for d in dicts]
        return dicts

    def _task_escalation_records(
        task_id: str,
        *,
        status: str | None = None,
        level: int | None = None,
        agent_role: str | None = None,
        compact: bool = False,
    ) -> list[dict[str, Any]]:
        escalations = queue.get_by_task(
            task_id, status=status, level=level, agent_role=agent_role,
        )
        if compact:
            return [
                _compact_escalation(d, _COMPACT_ESCALATION_FIELDS)
                for d in (e.to_dict() for e in escalations)
            ]
        return [e.to_dict() for e in escalations]

    @mcp.tool()
    def get_task_escalations(
        task_id: str,
        status: str | None = None,
        level: int | None = None,
        agent_role: str | None = None,
        compact: bool = False,
        project_root: str | None = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """List EVERY escalation ever filed for a task — ARCHIVE-INCLUSIVE by default.

        This is the archive-inclusive counterpart to
        ``get_pending_escalations(task_id=...)``.  When an escalation is
        resolved or dismissed its file is MOVED out of the queue root into
        ``data/escalations/archive/<date>/``, where the pending-only lookup
        cannot see it — by design.  This tool scans the queue root PLUS that
        archive, so a human-resolved record still shows up here.

        **Evidence-of-absence contract (read this before asserting a gap).**
        An empty ``get_pending_escalations(task_id=...)`` result is NOT
        evidence that an escalation record never existed — it is the EXPECTED
        result once a human has resolved the record.  An empty
        ``get_task_escalations(task_id=...)`` result is evidence of absence
        **for the queue THIS server is backed by, and for nothing else.**
        ``create_server`` backs more than one queue (the orchestrator queue and
        the reconciliation queue are separate stores), so a caller connected to
        one of them learns nothing about records in the other: confirm which
        queue you are talking to before reading any [] as a gap.  Auditing a
        ``done`` ``task_kind='deterministic'`` gate task whose
        ``done_provenance.kind`` is ``'deterministic-gate'``?  Those records live in the
        ORCHESTRATOR queue — call this tool against THAT server before emitting
        any finding, flag, memory or remediation task claiming the escalation
        record was never written.  (Reconciliation stages are denied this tool
        outright — see DISALLOW_ESCALATION_READS in fused-memory's
        reconciliation/cli_stage_runner.py — precisely because their connection
        is to the other store.)

        *status* — ``None`` (default) returns records in every state,
        scanning root + archive.  ``'pending'`` short-circuits to the
        root-only fast path.  Any other value (``'resolved'``,
        ``'dismissed'``, …) filters across both tiers.

        *level* — 0 = L0 (agent→steward), 1 = L1 (steward/workflow→
        auto-watcher), 2 = L2 (auto-watcher→human).  ``None`` = no filter.

        *agent_role* — restricts to escalations filed by that exact role
        (e.g. ``'deterministic'`` for deterministic-gate records).
        ``None`` = no filter.

        *compact* — when True, each dict is projected to the same
        triage-relevant field subset ``get_pending_escalations(compact=True)``
        returns, so the two task-scoped lookups are shape-compatible.

        *project_root* — optional. When given, it must name the project root
        this store serves; otherwise the call returns ``{'error': ...}``
        naming both stores (or naming the reconciliation store) instead of a
        list. Omitted, the call is unchanged. The rule is
        ``escalation.project_root_guard::ProjectRootGuard``'s.

        No connection-capability gate applies: this is a read-only lookup,
        mirroring ``get_escalation``.
        """
        if (refusal := project_root_guard.check(project_root)) is not None:
            return refusal
        return _task_escalation_records(
            task_id, status=status, level=level, agent_role=agent_role, compact=compact,
        )

    @mcp.tool()
    def get_task_escalation_history(
        task_id: str,
        level: int | None = None,
        project_root: str | None = None,
    ) -> dict[str, Any]:
        """Every escalation ever filed for a task, as a self-describing envelope.

        **ARCHIVE-INCLUSIVE BY CONSTRUCTION.** Returns pending AND resolved/
        dismissed records that have been moved into ``data/escalations/
        archive/<date>/``. This is the tool that answers "was an escalation
        EVER filed for this task?".

        Contrast with ``get_pending_escalations(task_id=...)``: that lookup
        is pending-only by design and returns ``[]`` for a task whose only
        escalation was resolved. That ``[]`` means "none currently OPEN",
        never "none ever filed" — do not read it as evidence of absence.

        Contrast with the sibling ``get_task_escalations``: both read
        through the same scan of the same underlying store, but
        that tool is the general FILTERABLE form — it accepts ``status``,
        ``agent_role`` and ``compact``, and returns a bare list. Reach for
        THIS tool when the question is the unfiltered ever-filed one and
        you want a self-describing answer: it cannot be narrowed to
        pending (no ``status`` parameter exists — that is deliberate, not
        an oversight, so a caller can never silently recreate the
        false-absence trap this tool exists to remove), and the envelope
        echoes what was asked so a ``count: 0`` is attributable to the query
        that produced it rather than an anonymous ``[]`` — attributable, but
        only within one store: see the evidence-of-absence contract below.

        **Evidence-of-absence contract (read this before asserting a gap).**
        That attribution holds **for the queue THIS server is backed by, and
        for nothing else.** ``create_server`` backs more than one queue (the
        orchestrator queue and the reconciliation queue are separate stores),
        so a caller connected to one of them learns nothing about records in
        the other: confirm which queue you are talking to before treating
        ``count: 0`` as proof that no record was ever filed. Auditing a
        ``done`` ``task_kind='deterministic'`` gate task whose
        ``done_provenance.kind`` is ``'deterministic-gate'``? Those records live in the
        ORCHESTRATOR queue — query THAT server before emitting any finding,
        flag, memory or remediation task claiming the escalation record was
        never written. (Reconciliation stages are denied this tool outright
        — see DISALLOW_ESCALATION_READS in fused-memory's
        reconciliation/cli_stage_runner.py — precisely because their
        connection is to the other store.)

        *level* — 0 = L0 (agent→steward), 1 = L1 (steward/workflow→
        auto-watcher), 2 = L2 (auto-watcher→human). ``None`` = no filter.
        Mirrors ``get_pending_escalations``'s ``level`` argument.

        *level_filter* (in the response) echoes the ``level`` argument back
        so a caller can never misread a filtered ``count == 0`` as "no
        escalation was ever filed for this task" — that confusion is the
        exact failure mode this tool exists to remove.

        Inherits the documented dedup and cross-tier pre-scan WARNING
        behaviour of ``escalation/queue.py::EscalationQueue.get_by_task``
        through the scan it shares with the sibling.

        A task with no matching records yields an empty envelope
        (``count == 0``), not an ``{'error': ...}`` dict — deliberately
        unlike the adjacent ``get_escalation``: this is a scan, not an id
        lookup, so zero matches is a valid answer rather than a failure.
        """
        if (refusal := project_root_guard.check(project_root)) is not None:
            return refusal
        escalations = _task_escalation_records(task_id, level=level)
        return {
            'task_id': task_id,
            'count': len(escalations),
            'level_filter': level,
            'escalations': escalations,
        }

    @mcp.tool()
    def get_escalation(
        escalation_id: str,
        project_root: str | None = None,
    ) -> dict[str, Any]:
        """Get a single escalation by ID."""
        if (refusal := project_root_guard.check(project_root)) is not None:
            return refusal
        esc = queue.get(escalation_id)
        if esc is None:
            return {'error': f'Escalation {escalation_id} not found'}
        return esc.to_dict()

    @mcp.tool()
    def stamp_triage(
        escalation_id: str,
        triaged_by: str | None = None,
        triage_note: str = '',
    ) -> dict[str, Any]:
        """Stamp a triage-ack ANNOTATION on a pending escalation.

        This is deliberately NOT gated by the connection-capability level
        check (contrast ``resolve_issue``): triage is metadata, not a state
        transition, so a {0,1}-level-capped connection (e.g. the auto-watcher)
        can annotate a pending L2 it is still forbidden to resolve. Gating
        this tool would defeat its purpose — the auto-watcher must be able to
        record that it assessed a pending L2 so future rotations skip
        re-deriving the same disposition every rotation.

        Delegates to ``queue.stamp_triage()``, which stamps pending records
        only (root-only load; never resurrects an archived/resolved record).
        Does not change ``status``, ``level``, or ``updated_at``.

        *triaged_by* attribution: when the connection sends an
        X-Escalation-Identity header, that identity overrides the *triaged_by*
        arg — mirroring ``resolve_issue``'s non-spoofable ``resolved_by``
        override (server.py's identity gate). This is attribution ONLY, never
        a deny path, so the tool stays ungated: reading the identity header
        must never turn an annotation into a level denial.

        Returns the updated record as a full dict on success, or
        ``{'error': ...}`` when *escalation_id* is not found or not pending.
        """
        identity = get_http_headers().get(_IDENTITY_HEADER)
        if identity is not None:
            triaged_by = identity
        esc = queue.stamp_triage(escalation_id, triaged_by=triaged_by, triage_note=triage_note)
        if esc is None:
            return {'error': f'Escalation {escalation_id} not found or not pending'}
        return esc.to_dict()

    @mcp.tool()
    def claim_policy_class(
        escalation_id: str,
        policy_class: str,
        clean: bool = False,
    ) -> dict[str, Any]:
        """Claim a pending escalation for one policy-table class before acting on it.

        EXECUTOR-ONLY (task 8422, ``plans/decision-stream-prd.md`` §5.2): any
        connection whose X-Escalation-Identity is not
        ``authority.EXECUTOR_IDENTITY``, header-less ones included, gets
        ``level_forbidden``.  A successful claim writes ``policy_class``,
        ``claimed_at`` and ``claimed_by`` and returns the full record.  The
        executor's later ``resolve_issue`` acts only under such a claim, and
        the coordinator is refused ``claimed_by_executor`` while it is fresh.

        Refused with ``claim_refused`` and a ``policy_refusal`` code when the
        record already carries a fresh claim (``already_claimed``, naming that
        claim's ``policy_class`` and ``claimed_at``), the class is ``off`` on
        this queue, the class is unknown or does not cover the record or this
        queue's kind, or the class writes files and *clean* is not True.
        *clean* is the executor's report that ``project_root`` has no
        uncommitted changes.  A record on the executor's deny list gets
        ``level_forbidden``.  A claim expires ``authority.CLAIM_TTL`` after
        ``claimed_at``.  ``stamp_triage`` stays ungated.
        """
        return perform_claim(
            queue,
            identity=get_http_headers().get(_IDENTITY_HEADER),
            escalation_id=escalation_id,
            policy_class=policy_class,
            clean=clean,
            queue_kind=queue_kind,
            now=datetime.now(UTC),
        )

    @mcp.tool()
    def declare_pin(
        escalation_id: str,
        declared_by: list[str],
        reason: str = '',
    ) -> dict[str, Any]:
        """Declare that something outside the escalation store RELIES on this
        pending record staying OPEN (task 4377).

        An open escalation is a PRESERVATION MECHANISM for its subject task:
        ``orchestrator/task_ground_truth.py::_RECOVERY`` has no row for the
        pinned shape, so the row falls through to ``RecoveryAction.LEAVE``.
        Closing the record flips ``has_open_escalation`` and the task reverts —
        which makes a close a state-changing act on the subject task even under
        ``action='close_only'``.  This tool is what makes that dependency
        DECLARABLE on the record itself, instead of living in prose (a deviation
        notice, an operator gate) that a bulk closer never reads.

        Once marked, ``resolve_issue`` REFUSES every action except ``park``
        (``resume`` / ``restart`` / ``abandon`` / ``close_only`` all archive the
        record) for this record AND for any L2 whose cascade would close it,
        unless the caller names its id in ``acknowledge_declared_pins``.  That
        acknowledgement is the ONLY release valve — this ships no un-declare
        verb, deliberately: withdrawal then happens at the moment of the close,
        named in the resolution, by the party actually spending the pin.

        *declared_by* names WHAT relies on the record staying open
        (``'task-3546-second-deviation-notice'``), NOT who stamped it.  Entries
        are stripped, blanks dropped, already-present entries dropped, then
        APPENDED in declaration order.  *reason* is the free-text why,
        overwritten only when non-empty.

        WHO CAN CALL THIS, stated because it is a real limitation and not an
        oversight: declaring is **operator/steward/interactive-session only**
        in this task's scope.  The escalation-watcher-auto rotation — the agent
        most likely to *notice* that a record is load-bearing — CANNOT declare
        one: ``orchestrator/src/orchestrator/harness.py::_WATCHER_ALLOWED_TOOLS``
        grants it ``stamp_triage`` (the ungated-annotation precedent this tool
        mirrors) but not ``declare_pin``, and dispatched task agents hold only
        ``escalate_info`` / ``escalate_blocker``
        (``orchestrator/src/orchestrator/agents/roles.py``).  Wiring the
        rotation as a writer is deliberately OUT OF SCOPE here — this task holds
        no lock on the orchestrator package — so until that follow-up lands, a
        watcher that spots a candidate pin REPORTS it (its skill says so) and a
        human or steward runs this tool.  Consequence worth naming: apart from
        human-curator-gate records, which the deterministic runner files
        already pinned
        (``orchestrator/src/orchestrator/deterministic_runner.py::curator_gate_pin``,
        task 3346), the refusal gate can only fire for records a human has
        actually marked, so the surviving sibling pin esc-3105-3 stays protected
        by prose until someone declares it.

        Two deliberate departures from ``stamp_triage``, its structural twin:

        - **NOT level-gated**, for ``stamp_triage``'s stated reason: a
          declaration is restrictive-only — it can never widen what a
          connection may do, only narrow it — so gating it would let a
          level-capped connection OBSERVE a pin it is forbidden to declare.
        - **The ``X-Escalation-Identity`` header is NOT read** to override
          *declared_by*.  ``resolved_by`` / ``triaged_by`` are WHO-acted
          attributions and the non-spoofable server override is right for
          those; ``pin_declared_by`` answers a different question — WHAT
          outside the store relies on this record — and overwriting it with a
          connection identity would destroy the single fact the field exists to
          carry, silently converting every declaration into "the watcher
          connection declared this", which names nothing a closer could go
          consult.  The asymmetry is deliberate; please do not "fix" it.

        Returns the updated record as a full dict on success.  The THREE
        non-success outcomes are distinguished so a caller is not left guessing
        — ``queue.declare_pin`` collapses them all into ``None``:

        - ``{'error': ..., 'code': 'empty_declared_by'}`` — *declared_by*
          normalises to nothing (checked here, before the queue is touched: a
          silent no-op would leave the declarer believing the record is
          protected when it is not).
        - ``{'error': ..., 'code': 'already_declared', 'pin_declared_by': [...],
          'pin_declared_reason': ...}`` — the record is found and pending and
          ALREADY carries every declarer named, so nothing was added.  An
          idempotent retry is the natural thing for an operator or a script to
          do, and reporting "not found" for it would be false about the record;
          the current declarers come back structurally (INV-2) so the caller
          need not parse the message.  NOTE this outcome also means *reason* was
          not updated — a wholly-redundant call writes nothing at all, so a
          rationale correction needs a declarer that is not already present.
        - ``{'error': ...}`` — the record is not in the queue root, is
          unparseable, or is not pending.
        """
        if not [entry for entry in declared_by if entry.strip()]:
            return {
                'error': (
                    f'declare_pin on {escalation_id} names no declarer: declared_by must '
                    'carry at least one non-blank entry naming WHAT relies on this record '
                    'staying open (e.g. "task-3546-second-deviation-notice"). '
                    'Nothing was stamped — the record is NOT protected.'
                ),
                'code': 'empty_declared_by',
            }
        esc = queue.declare_pin(escalation_id, declared_by=declared_by, reason=reason)
        if esc is None:
            # queue.declare_pin collapses several outcomes into None, and one of
            # them — a WHOLLY REDUNDANT re-declaration — is not a missing record
            # at all: the record is found, pending, and already carries every
            # declarer named.  Reporting "not found or not pending" for it would
            # be factually false about the record, and an idempotent retry (the
            # natural thing for an operator or a script to do) is exactly when
            # it happens.  So re-read before choosing the message.  A record
            # resolved between the two calls reads as non-pending here and
            # correctly falls through to the generic message.
            existing = queue.get(escalation_id)
            if existing is not None and existing.status == 'pending':
                return {
                    'error': (
                        f'Escalation {escalation_id} is ALREADY declared by '
                        f'{", ".join(existing.pin_declared_by)}; nothing was added. '
                        'The record IS protected — resolve_issue already refuses '
                        'every non-park action on it. NOTE: a wholly-redundant '
                        'call does not update `reason` either; to record a '
                        'different rationale, name a declarer not already present.'
                    ),
                    'code': 'already_declared',
                    # Structural, per INV-2 — a caller should never have to parse
                    # the message to recover what the record already carries.
                    'pin_declared_by': list(existing.pin_declared_by),
                    'pin_declared_reason': existing.pin_declared_reason,
                }
            return {'error': f'Escalation {escalation_id} not found or not pending'}
        return esc.to_dict()

    @mcp.tool()
    async def amend_escalation(
        escalation_id: str,
        summary: str = '',
        detail: str = '',
        options: list[str] | None = None,
        root_cause: str = '',
        agent_role: str = '',
    ) -> dict[str, Any]:
        """Append one framing amendment to a pending escalation (task 4886).

        Writes a ruling made elsewhere onto the record it rules on, without
        the side effects of the only other amendment writer, a
        ``promote_to_l2`` fold.  APPEND-ONLY and PENDING-ONLY (parked records
        included) via ``queue.amend``, which carries the full contract: the
        amendment caps and repeat suppression are the fold's, but there is NO
        severity floor, it is category-agnostic, and it never touches
        ``status`` / ``severity`` / ``level`` / ``members``, the resolution
        fields, the triage quad, the record's own framing or
        ``root_cause_variants``.

        Deliberately NOT gated by the connection-capability level check, for
        ``stamp_triage``'s reason: an annotation is not a state transition, so
        an L0/L1-capped connection may amend an L2 it cannot resolve.

        *agent_role* attribution: an X-Escalation-Identity header overrides
        the arg, mirroring ``triaged_by`` / ``resolved_by``.  Attribution only,
        never a deny path.

        A recorded amendment bumps ``updated_at``, the watcher's re-assess
        trigger (``updated_at > triaged_at``).

        Returns:

        - the full record dict plus ``amendment_recorded: True``;
        - the full record dict plus ``amendment_recorded: False`` and
          ``no_op_reason: 'repeat_framing'`` when the framing repeats what the
          record already says (a success: nothing new to record);
        - ``{'error', 'code': 'empty_amendment'}`` when every framing arg is
          empty;
        - ``{'error', 'code': 'not_pending', 'status'}`` when the record exists
          (archive included) but is not pending;
        - ``{'error', 'code': 'not_found'}`` otherwise.

        Queue I/O hops off the event loop: this server shares the
        ORCHESTRATOR's loop, and ``queue.amend`` fires no loop-affine callback,
        so the reason flock'd writes elsewhere stay inline (stated beside
        ``dedupe.py::submit_or_dedupe_off_loop``) does not apply.
        """
        identity = get_http_headers().get(_IDENTITY_HEADER)
        if identity is not None:
            agent_role = identity

        result = await asyncio.to_thread(
            queue.amend, escalation_id, root_cause=root_cause, summary=summary,
            detail=detail, options=options, agent_role=agent_role,
        )
        match result['status']:
            case 'amended':
                # An alarm whose census excluded a truncation source would
                # under-report exactly the cap pressure it exists to detect.
                if result['dropped'] > 0:
                    await _report_amendment_truncation_storm(escalation_id)
                return {**result['escalation'].to_dict(), 'amendment_recorded': True}
            case 'repeat_framing':
                return {
                    **result['escalation'].to_dict(),
                    'amendment_recorded': False,
                    'no_op_reason': 'repeat_framing',
                }
            case 'not_pending':
                return _amend_not_pending_refusal(escalation_id, result['escalation'].status)
            case 'no_framing':
                return {
                    'error': (
                        f'amend_escalation on {escalation_id} carries no framing: pass '
                        'at least one of summary / detail / options / root_cause. '
                        'Nothing was recorded.'
                    ),
                    'code': 'empty_amendment',
                }
            case 'not_found':
                # queue.amend reads the queue root only, and a closed record
                # lives in the archive.  Read-only, so it resurrects nothing.
                archived = await asyncio.to_thread(queue.get, escalation_id)
                if archived is not None and archived.status != 'pending':
                    return _amend_not_pending_refusal(escalation_id, archived.status)
                return {'error': f'Escalation {escalation_id} not found', 'code': 'not_found'}
            case unhandled:
                assert_never(unhandled)

    # --- L2 promotion tool ---

    @mcp.tool()
    async def promote_to_l2(
        task_id: str,
        agent_role: str,
        member_ids: list[str],
        root_cause: str,
        evidence: str,
        options: list[str],
        summary: str,
        category: str = 'design_concern',
        severity: str | None = None,
    ) -> dict[str, Any]:
        """Promote one or more L1 escalations to an L2 cluster (human-facing).

        This tool is for the auto-watcher to file a cluster of related L1
        escalations as a single L2 decision point.  The L2 records the member
        L1 ids, the root-cause dedup key, and the proposed options for human
        resolution.  When the human resolves (or dismisses) the L2, the
        resolution cascades automatically to all member L1s.

        **Root-cause dedup**: if a pending L2 with the same *root_cause* already
        exists, this call UPDATES that existing L2 (appends new members) rather
        than filing a duplicate.  "Same" means the same CANONICAL FORM, not the
        same bytes (task 3998): two promotes describing one cause but spelled
        differently — differing only in case, in whitespace runs or in
        punctuation — now fold into the first instead of minting two decision
        points for one incident.  Canonicalisation happens once, in
        ``escalation.canonical.canonical_root_cause``, and only at COMPARE time:
        the surviving record's own ``root_cause`` is never rewritten to the
        canonical form.  Punctuation is treated as a SEPARATOR rather than
        deleted, so keys whose identity lives in delimited segments
        (``risk:3184`` vs ``risk:318:4``) stay distinct.  The response ``status``
        distinguishes the two
        outcomes: ``'created'`` for a new L2, ``'updated'`` for an append.  An
        append RAISES the existing L2's severity when the incoming members (or
        an explicit *severity*) justify it, and never lowers it — an L2's
        severity is monotonically non-decreasing after mint, so a record cannot
        be quieted out from under a human already looking at it.  An append also
        APPENDS this call's *root_cause*/*evidence*/*options*/*summary* to the
        existing L2's ``amendments`` list rather than discarding them (task
        3997): the record's OWN framing stays immutable, but the framing a fold
        carried in is no longer lost.  That list is bounded — oldest-shed at
        ``escalation/src/escalation/amendments.py::MAX_AMENDMENTS``, with every
        drop counted in the record's ``amendments_truncated``.  The info-only
        refusal (see *severity*) is judged BEFORE this fold, so an all-info
        cluster is never folded into an already-pending L2 either.

        **An L1 joins at most one pending L2** (task 3587).  A member id that
        another pending L2 already lists is filtered out of both the create and
        the fold, and every judgement below — eval lane, severity, info-only,
        sentinel identity — runs over the JOINING members only.  The fold
        target itself is not a co-parent, so a re-promote under its own root
        cause still folds.  Why: resolution cascades only downward, so when one
        of two parents closes, the other is left pending over dismissed members
        (esc-3713-9 in esc-3713-10 and esc-3713-12).  The parent index is
        ``escalation/src/escalation/queue.py::index_pending_l2_parents``.

        **Members stay at L1**: the member L1 escalations are referenced but
        NOT promoted; they remain pending at L1 until the L2 is resolved.

        **Bypasses chokepoint**: this tool calls ``queue.submit()`` directly
        (create path) or ``queue.add_members_to_l2()`` (update path).  The
        terminal-task auto-resolve gate and severity→level=2 gate in
        ``_chokepoint_or_submit`` are intentionally bypassed — L2 is set
        explicitly by this tool.  Because that severity→level gate is bypassed
        by design, nothing else reconciles an L2's severity with the records it
        clusters; the inherited default below is what does it.  The one
        filing-provenance gate this tool does honour is the eval-lane refusal
        below.

        **Identity gate** (PRD task-status-authority C8/D7): the create side
        is gated by ``escalation.authority.PROMOTE_ALLOWED`` — a connection
        asserting an ``X-Escalation-Identity`` not in that set is denied
        (``{'error': ..., 'code': 'level_forbidden'}``, no L2 minted); a
        header-less connection (no identity asserted) is always allowed.

        **Eval-lane refusal** (task 3096): a *task_id* with eval-lane
        provenance (``shared/src/shared/eval_lane.py``) is refused with
        ``code: 'eval_lane_contained'`` right after the identity gate, before
        any read; a member whose own record carries eval-lane provenance is
        refused the same way right after the member read, whatever the
        *task_id*.  Both precede the create AND the fold path, so an eval-lane
        record can never be minted into, or folded into, a production L2.
        Close the eval-lane member L1s with ``close_only`` instead.

        **Sentinel-bound members** (task 4541): when at least one member
        resolves and EVERY resolved member was filed under a role in
        ``escalation.authority.PROMOTE_SENTINEL_BOUND_ROLES`` (the
        sentinel-filed orchestrator alarms; that frozenset is the list), a new
        L2 must be minted under one of those members' own task ids.  Any other
        *task_id* is refused with
        ``code: 'sentinel_task_id_required'`` and ``required_task_ids`` —
        re-issue with one of them — and nothing is minted, for header-less
        callers too.  Why: see
        ``orchestrator/src/orchestrator/recovery_emission.py::RECOVERY_VETO_STREAK_SENTINEL_PREFIX``.
        Unresolvable member ids are ignored (fail-open), a cluster with any
        ordinary member is unconstrained, and a fold into an existing L2 is
        never refused, since nothing is minted under the caller's *task_id*.

        Parameters
        ----------
        task_id:
            Passed to ``queue.make_id()`` for id generation.  Typically the
            first member L1's task id.
        agent_role:
            Caller identity, e.g. ``'escalation-watcher-auto'``.
        member_ids:
            Non-empty list of L1 escalation ids forming this cluster.
            Passing an empty list returns ``{'error': ...}``.
        root_cause:
            Non-empty dedup key, matched on its CANONICAL FORM (task 3998):
            ``escalation.canonical.canonical_root_cause`` is the single
            canonicalisation site, and near-duplicates differing only in case,
            whitespace or punctuation therefore FOLD into the existing L2 rather
            than minting a second decision point for one incident.  Input that
            is whitespace-only — or whose canonical form is empty, i.e. a key of
            pure punctuation like ``'::'`` — returns ``{'error': ...}`` (mirrors
            ``find_pending_l2_by_root_cause``'s falsy-key guard, which is now on
            the canonical form).  The record's own ``root_cause`` is stored and
            displayed VERBATIM; the canonical form is never persisted.
        evidence:
            Supporting context — stored in the escalation's ``detail`` field.
        options:
            Proposed resolution paths, e.g. ``['A: rollback', 'B: fix forward',
            'C: something else']``.
        summary:
            One-line cluster hypothesis.
        category:
            Escalation category; defaults to ``'design_concern'``.  Must be a
            registered ``escalation.categories.EscalationCategory`` value; an
            unregistered one is rejected with an ``{'error': ...}`` response
            naming the closest registered values.
        severity:
            Severity tag, decoupled from ``level=2`` — the tool sets
            ``level=2`` explicitly.  **Omit it (or pass ``None``) and the L2
            INHERITS ``max(member severities)``** — this is the correct default
            in the overwhelming majority of cases, and is what stops a cluster
            of purely-informational L1s from being born ``'blocking'`` and
            paging a human (task 3976).  An omitted severity whose members
            derive ``'info'`` is REFUSED rather than minted or folded (PRD
            ``plans/info-l0-disposition-router-prd.md`` D4, task 5222): see
            **Info-only refusal** under Response shapes.  An explicit value
            bypasses that refusal in both directions.

            An EXPLICIT value overrides the derivation in BOTH directions at
            mint time.  Upward in particular stays fully available and is not
            discouraged: a cluster of individually-informational findings CAN
            be collectively blocking, and a caller whose RCA concluded that
            should say so explicitly.  (Post-mint the update path applies a
            monotonic floor and will not accept a demotion — see
            **Root-cause dedup**.)

            The derivation ranges over ``models.KNOWN_SEVERITIES`` ONLY: a
            member that does not resolve, or that resolves carrying an
            out-of-vocabulary severity (nothing validates a record's severity
            on write), contributes nothing and is named at WARNING.  A
            partially usable set derives from the usable subset, so the filed
            severity is always a member of the vocabulary.

            When NO member yields a usable severity the two paths fail safe in
            DIFFERENT directions.  CREATE must pick something, so it fails safe
            UP to ``'blocking'``.  UPDATE deliberately does not: the existing
            L2 already carries a severity derived from real members, so it is
            left untouched (no floor, no ``updated_at`` bump) rather than being
            inflated on nothing more than a typo'd or momentarily unreadable
            member id.

            An explicit value must be one of ``models.KNOWN_SEVERITIES``;
            unknown values return ``{'error': ...}`` (mirrors
            ``escalate_blocker`` validation) and mint nothing.

            **An inherited ``'info'`` L2 is deliberately NON_PINNING.**  Task
            3976's inherited default is the first path that MINTS a fresh L2
            at ``'info'``: before it, every freshly filed L2 was at least
            ``'blocking'`` and classified ``QUEUE_HANDOFF`` in
            ``escalation.pins``, and the only info-severity L2s were ones
            ``escalation.queue.EscalationQueue.park()`` promoted from an
            already-open L0/L1.  Since task 5222 a silent all-info promote
            mints nothing, so an info L2 now comes only from an explicit
            ``severity='info'`` or from ``park()``.  Link 1 in
            ``escalation.pins`` short-circuits
            on ``severity == 'info'`` BEFORE the ``level != 0`` link — "an
            info record never pins, at any level" — so such an info L2
            does not veto its subject task's ``done`` flip.  That is the
            INTENDED semantics and was considered here, not an oversight: the
            members it clusters were themselves non-pinning, and a record that
            does not merit a human's attention must not hold a task open
            waiting for one.  An L2 that genuinely should pin is one whose
            members are genuinely non-info, or one the caller filed with an
            explicit upward *severity*.

        Response shapes
        ---------------
        Create (new L2)::

            {'id': <new_id>, 'status': 'created', 'members': [<member_ids>],
             'severity': <severity_filed>}

        Update (existing pending L2 with same root_cause)::

            {'id': <existing_id>, 'status': 'updated', 'members': [<all_members>],
             'severity': <severity_after_floor>,
             'amendment_recorded': <bool>, 'amendments': <int>}

        ``amendment_recorded`` is True when THIS call's framing was appended.
        It is reported by ``add_members_to_l2`` from inside its own write lock
        (``queue.AmendmentOutcome``), so it describes this call's write exactly
        — not a difference inferred from a pre-read, which cost an extra record
        parse per fold and raced concurrent folds in either direction.  A
        framing-free or framing-identical re-promote appends nothing and
        correctly reports False.  ``amendments`` is the resulting list length,
        which saturates at
        ``escalation/src/escalation/amendments.py::MAX_AMENDMENTS``.

        ``severity`` reports what was ACTUALLY filed, which for a caller that
        omitted the argument is how the inherited value becomes visible — and
        on the update path is the post-floor value, not the argument.

        Both shapes gain ``'already_clustered': {<member>: [<sorted pending
        L2 ids>]}`` when, and only when, a member was filtered out because
        another pending L2 already lists it; otherwise they are unchanged.

        Already-clustered refusal (every member already belongs to another
        pending L2; nothing is minted and nothing is folded)::

            {'status': 'refused', 'code': 'members_already_clustered',
             'claimed': {<member>: [<sorted pending L2 ids>]},
             'next_action': 'amend or fold into the named parent instead'}

        Info-only refusal (an omitted *severity* whose members derive
        ``'info'``; nothing is minted and nothing is folded)::

            {'status': 'refused', 'code': 'info_only_cluster',
             'members': [<the info members the derivation used>],
             'unusable': [<ids that did not resolve, or carry an
                           out-of-vocabulary severity>],
             'derived_severity': 'info'}

        Error::

            {'error': '<reason>'}

        Eval-lane refusal (see **Eval-lane refusal**)::

            {'error': '<reason and next action>', 'code': 'eval_lane_contained'}

        Sentinel-bound refusal (see **Sentinel-bound members**)::

            {'error': '<reason>', 'code': 'sentinel_task_id_required',
             'required_task_ids': [<sorted sentinel task ids>]}
        """
        # Identity gate (PRD task-status-authority C8/D7 row C4) — checked
        # FIRST, before any validation or queue mutation, so a disallowed
        # caller mints nothing. Header-less (identity is None) stays
        # allowed, unchanged.
        identity = get_http_headers().get(_IDENTITY_HEADER)
        if identity is not None and identity not in PROMOTE_ALLOWED:
            return {
                'error': f'identity {identity!r} is not permitted to mint L2 escalations',
                'code': 'level_forbidden',
            }

        # The caller's task_id is judged here, before any read; each member's
        # own record is judged right after the member read below.
        eval_lane_reason = eval_lane_provenance(task_id)
        if eval_lane_reason is not None:
            logger.warning(
                'promote_to_l2 refused: eval-lane task_id=%r (%s); members=%s '
                'root_cause=%r',
                task_id, eval_lane_reason, member_ids, root_cause,
            )
            return _eval_lane_refusal(
                f'task_id {task_id!r} is an eval-lane artifact ({eval_lane_reason})'
            )

        # Validate required non-empty fields
        if not member_ids:
            return {'error': 'member_ids must be a non-empty list'}
        if not root_cause.strip():
            return {'error': 'root_cause must be a non-empty string'}
        # Stricter than `.strip()` since task 3998: matching is on the CANONICAL
        # form, so a key made only of punctuation/symbols ('::', '--') is not a
        # usable dedup key — it canonicalises to nothing and the dedup scan could
        # never find the L2 again, so every subsequent promote would mint another
        # one.  That is a silent, self-perpetuating duplicate source, which is the
        # exact defect class this task exists to reduce; refusing at the boundary
        # where the caller can still fix it is the loud-over-silent norm.
        # Measured safe: 0 of the 398 distinct live root_cause keys canonicalise
        # to empty, and `\w` is Unicode-aware so CJK and other non-Latin keys are
        # unaffected.
        if not canonical_root_cause(root_cause):
            return {
                'error': (
                    f'root_cause {root_cause!r} canonicalises to the empty string '
                    '(it carries no word characters, only punctuation/symbols), so '
                    'no L2 filed under it could ever be found again by the '
                    'root-cause dedup scan — every promote would mint another '
                    'duplicate. Supply a key with at least one word character.'
                ),
            }
        if severity is not None and severity not in KNOWN_SEVERITIES:
            return {
                'error': (
                    f'invalid severity {severity!r}; '
                    f'expected one of {sorted(KNOWN_SEVERITIES)}'
                ),
            }
        try:
            require_registered_category(category)
        except UnregisteredEscalationCategory as exc:
            return {'error': str(exc)}

        # Everything from here on is inside the lock: the FIND and the WRITE it
        # decides between must not interleave with another promote on this
        # loop.  The validations above stay OUTSIDE it and outside the hop, so
        # a rejected call still mints nothing and still costs no I/O.  The two
        # `await _report_*` calls stay INSIDE: neither helper takes this lock,
        # so no self-deadlock is possible, and breaking up a 120-line body to
        # shave a hold that only occurs on a rare threshold crossing would cost
        # more clarity than it buys.
        async with _promote_lock:
            # Validate FIRST, derive second — an invalid explicit severity must mint
            # nothing and must never be reachable past the derive branch.  Members
            # are read ONCE, per distinct id, and that one read feeds both the
            # severity fold and the sentinel-identity check; a duplicate id could
            # never change a max() fold anyway.
            #
            # `derived is None` means the members said nothing usable (no id
            # resolved, or every resolved member carried an out-of-vocabulary
            # severity).  The two paths below fail safe in DIFFERENT directions,
            # which is why the helper reports the fact instead of picking one.
            #
            # ONE hop for BOTH reads: they are adjacent with only pure-memory
            # severity resolution between them, so a single to_thread introduces
            # ONE yield point where two would introduce two — the same loop relief
            # for fewer interleavings to reason about.  _read_members'
            # per-member queue.get() can itself trigger a targeted archive rglob
            # via _locate_path, so it is a scan worth hopping rather than a cheap
            # read to leave behind.
            #
            # Every judgement below — eval lane, severity, info-only, sentinel
            # identity — is over the JOINING members only: an id another
            # pending L2 already holds never joins this one.
            def _read_for_promote():
                existing_id = queue.find_pending_l2_by_root_cause(root_cause)
                claimed = _claimed_members(queue, member_ids, fold_target=existing_id)
                members = _read_members(
                    queue, [mid for mid in member_ids if mid not in claimed],
                )
                derived = (
                    None if severity is not None or not members
                    else _derive_l2_severity(members)
                )
                return (
                    members,
                    derived,
                    existing_id,
                    claimed,
                    _sentinel_bound_task_ids(members),
                    _eval_lane_members(members),
                )

            (
                members, derived, existing_id, claimed, required_task_ids,
                eval_lane_members,
            ) = await asyncio.to_thread(_read_for_promote)

            if not members:
                logger.info(
                    'promote_to_l2: refused task_id=%r root_cause=%r; every member '
                    'already belongs to a pending L2: %s',
                    task_id, root_cause, claimed,
                )
                return _already_clustered_refusal(claimed)
            joining_ids = list(members)
            filtered = {'already_clustered': claimed} if claimed else {}

            if eval_lane_members:
                logger.warning(
                    'promote_to_l2 refused: eval-lane members %s under task_id=%r '
                    'root_cause=%r',
                    eval_lane_members, task_id, root_cause,
                )
                named = ', '.join(
                    f'{member_id} ({reason})'
                    for member_id, reason in eval_lane_members.items()
                )
                return _eval_lane_refusal(f'member(s) {named} are eval-lane artifacts')

            # PRD info-l0-disposition-router D4: a cluster whose members derive
            # 'info' never enters L2 by default — not minted, not folded into an
            # existing L2.  An explicit severity bypasses it in both directions.
            if severity is None and derived == 'info':
                logger.info(
                    'promote_to_l2: refused info-only cluster under task_id=%r '
                    'root_cause=%r; members=%s',
                    task_id, root_cause, member_ids,
                )
                return _info_only_refusal(members)

            # CREATE must land on some severity, so an underivable set fails safe
            # UP to 'blocking' — unchanged from before task 3976.
            effective_severity = (
                severity
                if severity is not None
                else (derived if derived is not None else 'blocking')
            )

            # UPDATE must NOT fail up: the existing L2 already carries a severity
            # derived from its real members, so an underivable set has nothing to
            # contribute and leaves the record (and its updated_at) alone.  Failing
            # up here would re-inflate a correctly-inherited info L2 to blocking on
            # nothing more than a typo'd or momentarily unreadable member id —
            # exactly the inflation this task removes.
            severity_floor = severity if severity is not None else derived

            # Dedup check (read above): an existing pending L2 with this root_cause.
            if existing_id is not None:
                # severity_floor is the caller's explicit value, or max(member
                # severities) over the ids in THIS call — exactly the floor the
                # incoming members justify — or None when they justify none, in
                # which case add_members_to_l2 leaves the severity untouched.
                # Upward-only inside add_members_to_l2, so an append can never
                # quiet an existing L2.
                # What this fold did to `amendments` is reported BY THE WRITER,
                # from inside `escalation_id_lock` where it is already computed —
                # not re-derived here from a pre-read plus a "did the count grow"
                # heuristic.  That heuristic cost a second full read+parse per fold
                # and was a real TOCTOU: the queue is built for cross-process
                # mutators, so a concurrent fold between the pre-read and the call
                # made the flag wrong in either direction.
                outcome: AmendmentOutcome = {
                    'recorded': False, 'dropped': 0,
                    'variant_added': False, 'variants': 0,
                }
                updated = queue.add_members_to_l2(
                    existing_id,
                    joining_ids,
                    severity_floor=severity_floor,
                    # The framing this promote carried in is APPENDED to the L2's
                    # `amendments` rather than discarded (task 3997, C2).  The
                    # record's OWN root_cause/detail/options/summary are untouched.
                    root_cause=root_cause,
                    evidence=evidence,
                    options=list(options),
                    summary=summary,
                    agent_role=agent_role,
                    outcome=outcome,
                )
                if updated is not None:
                    # INV-4: repeated truncation gets a HEARER, not just a WARNING.
                    # The trigger is this call's OWN shed count, so it fires on the
                    # event rather than on an inferred difference.  Purely additive —
                    # _report_amendment_truncation_storm never raises, so a failed
                    # report can never fail this fold.
                    if outcome['dropped']:
                        await _report_amendment_truncation_storm(existing_id)
                    # INV-4 for the failure canonicalisation INTRODUCES: over-folding.
                    # Exactly-once per L2 by construction — `variants` is monotone
                    # and increments by one, so the equality can only hold on the
                    # single fold that crosses.  Never fatal, same as above.
                    if (
                        outcome['variant_added']
                        and outcome['variants'] == _ROOT_CAUSE_OVERFOLD_VARIANT_THRESHOLD
                    ):
                        await _report_root_cause_overfold(existing_id, outcome['variants'])
                    return {
                        'id': existing_id,
                        'status': 'updated',
                        'members': updated.members,
                        # Read off the returned Escalation, so this is the
                        # POST-floor value rather than the argument.
                        'severity': updated.severity,
                        # Report the preservation, so a caller LEARNS its framing
                        # landed instead of having to re-read the record to find out.
                        'amendment_recorded': outcome['recorded'],
                        'amendments': len(updated.amendments),
                        **filtered,
                    }
                # Race: the pending L2 was resolved/archived between find and update.
                # Fall through to the create path so the caller gets a valid result
                # rather than a misleading {'status': 'updated', 'members': []}.
                logger.warning(
                    'promote_to_l2: pending L2 %s disappeared during member-update (race); '
                    'creating a new L2 for root_cause=%r',
                    existing_id, root_cause,
                )

            # Sentinel identity (task 4541): judged here, on the CREATE path only
            # — covering both the plain create and the fold-race fall-through —
            # because the invariant concerns what is MINTED; a fold keeps the
            # existing L2's own task_id and discards the caller's.
            if required_task_ids and task_id not in required_task_ids:
                required = sorted(required_task_ids)
                logger.info(
                    'promote_to_l2: refused task_id=%r for sentinel-bound members %s; '
                    'required one of %s',
                    task_id, joining_ids, required,
                )
                return {
                    'error': (
                        f'every resolvable member of {joining_ids} is a sentinel-class '
                        f'record, so the L2 must be minted under one of their own task '
                        f'ids {required}, not {task_id!r}: an L2 minted under the real '
                        'task id is read by every veto predicate on that task, so the '
                        'alarm about a hold would become part of the hold. Re-issue '
                        'with task_id set to one of required_task_ids.'
                    ),
                    'code': 'sentinel_task_id_required',
                    'required_task_ids': required,
                }

            # Create path: build a fresh L2 and submit it.  joining_ids is
            # already de-duplicated (_read_members keys on dict.fromkeys), so a
            # duplicate input id never becomes a duplicate on-disk member.
            # Task 3550: unstamped by design — level=2 (pins Link 3 -> QUEUE_HANDOFF
            # regardless of filing identity) and filed by a human/watcher promotion,
            # not by a task-workflow incarnation.
            esc_id = await asyncio.to_thread(queue.make_id, task_id)
            esc = Escalation(
                id=esc_id,
                task_id=task_id,
                agent_role=agent_role,
                severity=effective_severity,
                category=category,
                summary=summary,
                detail=evidence,
                level=2,
                members=joining_ids,
                root_cause=root_cause.strip(),
                options=list(options),
            )
            queue.submit(esc)
            return {
                'id': esc.id,
                'status': 'created',
                'members': esc.members,
                'severity': esc.severity,
                **filtered,
            }

    # --- Merge queue tools ---

    @mcp.tool()
    async def merge_request(
        task_id: str,
        branch: str,
        worktree: Annotated[str, Field(description=(
            "Absolute path of the task's own git worktree: the checkout the "
            'merge worker rebases and merges from, typically '
            '<project_root>/.worktrees/<task_id>.'
        ))],
        description: str = '',
        wait_secs: int = 0,
        verified_green: bool = False,
        retry_failed_only: bool = False,
        lane: str | None = None,
    ) -> dict[str, Any]:
        """Submit a merge request to the orchestrator merge queue.

        Use this instead of directly merging into main.  The merge worker
        handles verification, conflict detection, and atomic ref advancement.

        Invariant I1: no merge_request code path awaits longer than
        ``_MAX_WAIT_SECS`` (100 s).  The unbounded blocking path is deleted.

        *wait_secs* controls how long the call blocks:
        - ``0`` (default): return immediately — dispatched branch returns
          ``status='queued'``; coalesced branch returns ``status='attached'``.
          Shape: ``{status, request_id, snapshot_tip, generation, position,
          queue_depth, eta_seconds, lane, lane_source, lane_assigned_by,
          lane_applied}``, where ``position`` is ``int | None`` (see the
          Queued shape below).
        - ``>0``: server-clamped to ``≤_MAX_WAIT_SECS`` (100 s); bounded
          wait via ``asyncio.wait_for(asyncio.shield(future), clamp)``.
          Resolves within clamp → terminal outcome shape.
          Timeout → non-terminal ``status='queued'`` shape (shield ensures
          expiry never cancels the entry's future).

        *verified_green* — set True to vouch that the caller already ran a
        passing verification of this branch against its own base before
        submitting.  Only the caller can know this; the server cannot infer
        it.  When True (and an event store is wired), emits a
        ``workflow_verify`` event so the merge-skew classifier can attribute
        a later skewed merge failure to ``INTEGRATION_SKEW`` instead of
        degrading to ``INDETERMINATE``.  The vouch records the branch tip the
        server resolved: a redispatch at that tip skips VERIFY, and the
        stranded-green reaper and the architect's ready_to_merge gate treat
        that tip as verified.  The merge worker's own gate still runs.
        Default ``False`` — no attribution, emits nothing (mirrors the
        orchestrator's own emission at the VERIFY→REVIEW transition for its
        own submissions).

        *retry_failed_only* — set True to vouch that this request's post-merge
        verify retries should re-run only the previously-failed tests instead
        of a full re-verify (PRD docs/prds/verify-retry-failed-only.md task
        D1, following the same caller-vouched-bool shape as *verified_green*
        above).  Threaded onto the ``MergeRequest`` the worker dequeues so it
        is visible on ``req`` inside the worker's retry path
        (``orchestrator/merge_lane/post_merge_verify.py::run_post_merge_verify``).  Default ``False`` is a strict no-op —
        the retry-set primitive that consumes this flag ships separately
        (reify, PRD task D2), so today every value leaves behavior unchanged.

        *lane* — which merge-queue priority lane this submission belongs in:
        ``'high'`` or ``'normal'``.  Omit it (the default ``None``) to inherit
        the submitting task's ``metadata.merge_lane``.  Precedence is
        **``lane`` > ``metadata.merge_lane`` > ``'normal'``**, and an explicit
        argument wins even when it EQUALS the default — passing
        ``lane='normal'`` deliberately holds a ``metadata.merge_lane='high'``
        task back to the normal lane.  The third lane, ``'docs'``, only the
        queue assigns, to a docs-only request at intake
        (``orchestrator/src/orchestrator/merge_lane/lane_assignment.py``);
        naming it returns ``{error, code='queue_assigned_lane', hint}`` and
        enqueues nothing.

        Omitting it is not free: honouring ``metadata.merge_lane`` means
        reading the task, which costs one Taskmaster ``get_task`` with an
        internal ``timeout=15``, so a wedged task store delays every
        no-explicit-lane submission by up to that much before degrading the
        lane to ``'normal'``.  Passing *lane* explicitly skips the read
        entirely — reach for it if submissions are slow, or on a hotfix whose
        lane you are not willing to have degrade.

        Named ``lane``, not ``merge_lane``, because that is the word the whole
        merge-queue boundary already uses: ``MergeRequest.lane``,
        ``orchestrator/src/orchestrator/merge_lane/intake.py::MERGE_LANES``, and the
        ``lane`` field ``get_merge_queue`` emits per queue item.  The TASK
        METADATA key stays ``merge_lane`` because task metadata is one flat
        global namespace in which a bare ``lane`` would collide with the warm,
        offline and merge-worktree lanes this repo also has.

        An unrecognised value here is REJECTED — ``{error,
        code='invalid_lane', hint}``, nothing enqueued — while an unrecognised
        ``metadata.merge_lane`` still normalises silently to ``'normal'``.
        That asymmetry is deliberate — live caller intent must not be silently
        discarded; an inherited value must never be able to fail a submission
        — and the reason is stated once, in ``escalation/src/escalation/
        merge_lane_resolution.py``, which the other surfaces carrying this
        behaviour cite rather than restate.

        NOT separately access-gated, and deliberately so.
        ``mcp__escalation__merge_request`` appears in exactly ONE agent role's
        allow-list — ``orchestrator/src/orchestrator/agents/roles.py::STEWARD``
        — which the SDK enforces as a ceiling, so no rank-and-file agent role
        can reach this parameter to self-declare urgency.  Task 1689's
        anti-starvation constraint (``'high'`` is for the rare, gated
        hotfix/main-health class) is carried by that existing restriction plus
        the ``lane``/``lane_source`` audit echo on the response below, rather
        than by a second gate over an already-restricted set.

        That echo exists because the lane a submission GOT is otherwise
        unobservable to the submitter: omit *lane* and nothing in the response
        said whether ``metadata.merge_lane`` had been honoured, which is half
        of why the key could sit inert unnoticed.  ``lane_source`` rides with
        it because ``'normal'`` alone cannot distinguish "the task asked for
        normal" from "nothing asked at all" from "the task-store read failed"
        (``'unavailable'``, task 5564).  The rest of the audit trail is
        elsewhere: ``get_merge_queue`` carries ``lane`` per queue item, and
        the ``merge_queued`` event carries ``lane``, ``lane_assigned_by`` and
        ``submitted_lane``.  The response covers the half neither can: which
        source won, and anything at all about a coalesced submission that
        never becomes a queue item.

        Response shapes:
        - Normal outcome: ``{status, request_id, reason, conflict_details,
          push_status}`` (plus optional ``failure_diagnostic`` on failure).
          ``status`` is one of: ``done``, ``conflict``, ``blocked``,
          ``already_merged``, ``unknown_branch``, ``failed``.
          ``unknown_branch`` means the requested branch has no ref in the
          target repo — usually a merge_request mis-routed to the wrong
          repo's escalation MCP; check that the branch belongs here.
          ``request_id`` is the stable per-entry identity of this request
          (e.g. ``'mr-a1b2c3d4'``).
        - Queued: ``{status='queued', request_id, snapshot_tip, generation,
          position, queue_depth, eta_seconds, lane, lane_source,
          lane_assigned_by, lane_applied}``.  Branch was
          freshly dispatched (or wait_secs timeout expired).  ``lane`` is the
          lane the request was queued in; ``lane_assigned_by`` is
          ``'queue'`` when intake placed it in a queue-assigned lane
          (``'docs'``), else ``'submitter'``.  ``lane_source`` names which
          input won the submitter's lane —
          ``'argument'``, ``'task_metadata'``, ``'default'`` (the task was
          read and asked for nothing) or ``'unavailable'`` (the task-store
          read failed, so the lane fell open to ``'normal'`` without finding
          out what the task asked for; tasks 4888, 5564).
          ``lane_applied`` is True here: the lane rode the enqueued request.
          ``position`` is ``int | None``;
          ``None`` means the live merge-worker snapshot was unavailable, so
          render it as "unknown" — NEVER as front-of-queue (task 5368).
        - Attached: ``{status='attached', request_id, snapshot_tip, generation,
          position, queue_depth, eta_seconds, lane, lane_source,
          lane_assigned_by, lane_applied, inflight_task_id, source,
          inflight_request_id, poll_by, pollable}``.
          Branch is
          already in-flight; request_id is the *existing* entry's id (D8), not
          the submitting call's id.  ``lane``/``lane_source`` describe THIS
          submission's resolution, not the in-flight entry's own lane —
          attaching does not move that entry between lanes, so
          ``lane_applied`` is **False** here and the resolution is audit only.
          Branch on ``lane_applied``, never on ``lane`` alone: a ``lane='high'``
          hotfix that coalesced is riding a possibly-``'normal'`` in-flight
          entry.  To actually get the high lane, ``merge_relane`` that
          entry while it still waits for the merger; once it has been picked,
          ``merge_cancel`` it and resubmit, or wait for it and resubmit after.
          The in-flight entry's OWN lane is not echoed here — this arm can
          reach a foreign or pre-restart merger for which no in-process entry
          exists at all (``poll_by='branch'``), so it is not knowable
          uniformly; read it from ``get_merge_queue`` instead.
          ``inflight_task_id`` is the authoritative
          poll handle (merge_status accepts task_id per D10).
          ``source`` names which coalesce arm attached (``'registry'`` /
          ``'worktree'``).  ``inflight_request_id`` is the in-flight entry's id
          when one is known, else None.  ``poll_by`` (task 3148) names WHICH
          handle to poll, so the caller never has to re-derive the remedy:

          * ``'request_id'`` — poll ``merge_status(request_id)``; the returned
            ``request_id`` IS the in-flight entry's id.
          * ``'task_id'`` — no in-flight request_id is known (e.g. a legacy
            registry entry predating the field), so the returned ``request_id``
            fell back to the *submitting* call's id and is NOT a handle; poll
            ``merge_status(task_id=inflight_task_id)`` instead (D10).
          * ``'branch'`` — NEITHER handle is known (the disk-scan/worktree
            arm: a foreign or pre-restart merger owns the tree, so there is no
            in-process entry, no retention alias, and no waiter).  The returned
            ``request_id`` was never enqueued and ``merge_status`` on it
            resolves ``'no_record'`` — poll by branch / ``get_merge_queue``, and
            do NOT read a first-tick ``'no_record'`` as a terminal failure.

          ``pollable`` is the boolean shorthand ``poll_by != 'branch'`` — i.e.
          "this response carries a handle naming the in-flight merge".  Both
          caller-side docs (skills/unblock/SKILL.md step 7;
          skills/merge-queue/SKILL.md "Poll for completion" + §5) consume
          this disclosure — picking the poll handle and gating
          ``merge_cancel`` off ``poll_by``/``pollable`` rather than assuming
          submit-then-poll-by-request_id and an unconditional
          ``merge_cancel`` on the attached request_id.
        - Duplicate-in-verify reject (C3/D3): ``{error, code='duplicate_in_verify',
          existing_mr, existing_sha, verify_age_secs, hint='merge_cancel then
          resubmit'}``.  Returned when a *newer* SHA for the branch is submitted
          while its earlier SHA is already IN VERIFY — the gate refuses to
          supersede a live verify.  ``existing_mr``/``existing_sha`` identify the
          in-flight entry's request_id/tip (D8); ``verify_age_secs`` is how long
          that verify has been running.  Cancel it (merge_cancel) then resubmit.
        - Invalid-lane reject (task 4888): ``{error, code='invalid_lane',
          hint}``.  Returned when *lane* is not a ``MERGE_LANES`` member.
          Nothing is enqueued, no future is created, and no git or task-metadata
          work is done — validation is pure and runs first, so a typo costs the
          caller only the round-trip that told them about it.
        - Already merged: ``{status='already_merged', commit, reason='',
          conflict_details='', push_status=None}``.  Either the branch tip is
          already an ancestor of main AND the branch is not degenerate — i.e.
          it advanced past its recorded ``branch_base_sha``; a zero-commit
          branch is parked at an OLD main commit, which satisfies ancestry
          while carrying none of the task's work (task 3103)
          (fast-path — no enqueue, no request_id)
          or the worker detected the branch was already merged via merge marker
          (worker-path — also carries request_id and a None commit from
          outcome.merge_sha).  The degeneracy guard REDIRECTS a degenerate
          branch from the fast path to the worker rather than eliminating it:
          the worker reaches ``already_merged`` by its own ancestry
          short-circuit, so this status is still reachable for that shape — but
          it arrives with ``commit=None`` and a request_id instead of the
          parked foreign SHA.  All keys are present in both paths; callers
          can safely read reason/conflict_details/push_status without KeyError.
        """
        if merge_queue is None:
            return {'error': 'Merge queue not available — orchestrator not running'}
        if orch_config is None:
            return {'error': 'Merge queue available but no orchestrator config — cannot verify'}

        # Lane validation, ordered FIRST among this tool's real work: before
        # git_ops_for_scan is resolved and before any await, so a typo'd lane
        # pays no ref read and no Taskmaster get_task round-trip (task 4888,
        # pinned by test_merge_request_lane.py).  It sits just BELOW the two
        # availability guards rather than above them because it needs the
        # orchestrator-side MERGE_LANES vocabulary, and a non-None merge_queue
        # is what proves the orchestrator package is importable here — above
        # them, a standalone server would raise ImportError instead of
        # returning its 'not available' answer.
        try:
            validated_lane = validate_requested_lane(lane)
        except QueueAssignedLane as exc:
            return {
                'error': f'merge lane {exc.value!r} is assigned by the queue',
                'code': 'queue_assigned_lane',
                'hint': (
                    f"the queue assigns {exc.value!r} to docs-only requests: submit "
                    "'normal' or omit the lane"
                ),
            }
        except InvalidMergeLane as exc:
            # Same {error, code, hint} envelope as the duplicate_in_verify
            # reject below; callers branch on `code`, never on the prose.  The
            # hint renders the vocabulary carried on the exception, so it can
            # never drift from the tuple the check keyed on.
            valid = ', '.join(repr(v) for v in exc.valid_lanes)
            return {
                'error': f'invalid merge lane {exc.value!r}',
                'code': 'invalid_lane',
                'hint': f'lane must be one of: {valid} (omit it to inherit metadata.merge_lane)',
            }

        # Runtime-only reverse import: orchestrator depends on escalation, not
        # vice versa, so this lazy import deliberately avoids a static cycle. It
        # resolves at runtime because the escalation server is hosted inside the
        # orchestrator process.
        from orchestrator.merge_lane import (
            MergeOutcome,
            MergeRequest,
            QueuedBranch,
            WaiterRecord,
            coalesce_or_enqueue_merge_request,
            patch_content_contained,
        )
        from orchestrator.merge_lane.landing_evidence import (
            branch_is_degenerate,
        )
        from orchestrator.merge_lane.lane_assignment import lane_assigned_by

        # Single git_ops handle reused for both the already_merged fast-path
        # (below) and the coalesce-gate disk-scan (coalesce_or_enqueue call).
        # git_ops=None means no harness is wired (standalone / tests without
        # orchestrator) — both paths degrade gracefully to no-op.
        git_ops_for_scan = getattr(harness, 'git_ops', None)

        # PRD I4 — already_merged fast-path: if the branch tip is already an
        # ancestor of main, the submission is guaranteed-redundant.  Return
        # {status:'already_merged', commit} immediately — NO enqueue, NO
        # merge_queued event, NO asyncio.Future created (avoids an orphan future).
        # resolve_branch_sha uses the full ref 'task/<branch>' per the worker
        # convention (merge_queue.py:3796, git_ops.py:1461).  A missing branch
        # (tip=None) falls through to the normal enqueue so the worker still
        # emits its unknown_branch outcome, preserving existing semantics.
        # git_ops=None (standalone) skips the fast-path entirely.
        # The resolved tip is also stored as merge_req.snapshot_tip (β1 D8).
        #
        # full_branch and the metadata memo are hoisted ABOVE the block because
        # the lane fallback (task 4888) needs both on the standalone path too,
        # where git_ops is None and the fast path never runs.  Neither hoisted
        # line does any work: canonical_queued_branch_name is pure, and
        # _task_metadata_once() is only DEFINED here, never called.
        full_branch = canonical_queued_branch_name(branch, orch_config.git.branch_prefix)

        _task_metadata: git_authority.TaskMetadataResult | None = None

        async def _task_metadata_once() -> git_authority.TaskMetadataResult:
            """The task's metadata, read AT MOST ONCE per merge_request call.

            ``git_authority.task_metadata`` is uncached — every call is a fresh
            ``scheduler.read_task`` → Taskmaster MCP dispatch with an internal
            ``timeout=15`` (``orchestrator/src/orchestrator/scheduler.py::
            Scheduler.read_task``).  It has two consumers here, the degeneracy
            probe and the lane fallback, and this memo is what keeps the count
            per call at 0 or 1 and makes 2 unreachable
            (test_merge_request_lane.py::TestMetadataReadIsPaidAtMostOnce).

            The tid is derived from the BRANCH, never from the caller-supplied
            ``task_id`` parameter (review #6) — see ``_declined()`` below for
            why that distinction is load-bearing.  ``site='merge_request'``
            (review #3) names this writer in the degradation warning.
            """
            nonlocal _task_metadata
            if _task_metadata is None:
                _task_metadata = await git_authority.task_metadata(
                    harness,
                    bare_queued_branch_id(branch, orch_config.git.branch_prefix),
                    site='merge_request',
                )
            return _task_metadata

        resolved_tip: str | None = None
        if git_ops_for_scan is not None:
            resolved_tip = await git_ops_for_scan.resolve_branch_sha(full_branch)
            # Shape converged with worker-path already_merged (suggestion 1).
            # request_id is absent: the fast-path short-circuits before any
            # MergeRequest entry is constructed (no entry → no id).  Built once
            # so the is_ancestor arm and the patch-id backstop arm return a
            # byte-identical response.
            already_merged_response = {
                'status': 'already_merged',
                'commit': resolved_tip,
                'reason': '',
                'conflict_details': '',
                'push_status': None,
            }
            # Degeneracy guard (task 3103).  Gates BOTH fast-path arms,
            # deliberately.  patch_content_contained runs
            # `git cherry <main> <tip>` and returns True when no `+` lines
            # appear, which for a ZERO-COMMIT branch is true VACUOUSLY (git
            # emits nothing), so gating only the is_ancestor arm would leak the
            # degenerate branch into the backstop and still return
            # {status:'already_merged', commit:<parked foreign SHA>} — a phantom
            # done on a WRITE path (the runbooks treat already_merged the same
            # as done and stamp done_provenance from result['commit']).  The
            # 2945 backstop's own logic is untouched: a rebased landing has
            # commits beyond its base, so it is non-degenerate by construction
            # and this guard never fires on it.
            #
            # Evaluated LAST in each arm, and memoized across the two (review
            # #1).  The guard's only power is to SUPPRESS an already_merged
            # return, so running it before the arm test would be pure cost on
            # the overwhelmingly common submission where neither arm hits.
            # Ordering it after the arm test is logically identical
            # (`not degenerate and (A or B)` ≡ `(A and not degenerate) or
            # (B and not degenerate)`) and keeps the PROBE — the git work —
            # off that common path.
            #
            # What the metadata read costs, stated as it now is (task 4888).
            # At most ONE `scheduler.read_task` per merge_request call — a
            # Taskmaster MCP dispatch with an internal timeout=15
            # (`orchestrator/src/orchestrator/scheduler.py::Scheduler.
            # read_task`) — shared via `_task_metadata_once()` between this
            # probe and the lane fallback.  It is never paid twice, and never
            # paid at all when the caller supplies an explicit `lane`; it IS
            # paid on every no-explicit-lane submission, including the common
            # one where neither arm hits, because honouring
            # `metadata.merge_lane` requires reading the metadata.  That is
            # accepted: the submit path already awaits resolve_branch_sha, an
            # is_ancestor, a `git cherry` patch-id scan and an on-disk
            # `_merge-*` worktree scan, so one bounded MCP read is the same
            # order as work already here.  (A previous version of this comment
            # claimed the read was paid "only when an arm is about to return";
            # that stopped being true when the lane fallback landed.)
            #
            # THE TAIL, stated because the mean is not the whole cost.  That
            # timeout=15 is the read's WORST case, not its typical one: a
            # wedged or merely slow task store makes every no-explicit-lane
            # submission block up to ~15s before `task_metadata` fails open to
            # {} and the lane degrades to 'normal' — including the high-lane
            # hotfix submissions this parameter exists for, on a path that paid
            # zero task-store reads before task 4888.  The escape hatch is the
            # precedence rule itself and needs no new machinery: an explicit
            # `lane=` skips the read entirely, which the parameter's own
            # docstring now says so a caller who cannot afford the tail can act
            # on it.  A SHORTER timeout for this arm alone (`asyncio.wait_for`,
            # ~2s) was considered and declined — it would turn a store that is
            # merely slow into a silent lane downgrade at a threshold no
            # measurement here justifies, and report it as
            # `lane_source='default'`, i.e. "nothing asked at all" when the
            # truth is "we could not find out".  Since task 5564 a failed
            # read is reported as `lane_source='unavailable'` instead, so a
            # degraded store is distinguishable from a healthy no-op
            # submission — but a shorter timeout would still make that
            # downgrade routine, which is why it stays declined.
            #
            # Fail-soft with its OWN try/except (merge_request's fast-path has
            # no enclosing fire-safe wrapper): a probe fault must never break
            # submission.
            #
            # What declining the fast path actually does.  NOT "the worker
            # re-detects already-merged, a redundant no-op merge" — the worker
            # performs no merge at all here.  merge_queue.py:5616 finds
            # effective_tip (the parked base) an ancestor of main;
            # _already_merged_is_genuine (:5455) resolves candidate_tip to that
            # same parked base and returns True at its FIRST ancestry check
            # (:5515); :5650 returns a terminal MergeOutcome('already_merged')
            # with merge_sha=None, which the terminal-outcome block below maps
            # to {'status':'already_merged', 'commit': None, 'request_id': ...}.
            # A degenerate branch is therefore REDIRECTED to the worker, not
            # eliminated, and this guard buys exactly three things:
            #   (i)   the submit-time response can no longer carry the parked
            #         foreign SHA as 'commit', which skills/unblock/SKILL.md
            #         stamps verbatim as done_provenance={"commit": ...} — a
            #         fabricated provenance record pointing at an unrelated
            #         task's commit;
            #   (ii)  the submission becomes an auditable queue record (a
            #         request_id and a merge_queued event) instead of a silent
            #         submit-time short-circuit;
            #   (iii) on the worker path 'commit' is None, which routes that
            #         same runbook clause to its exact-subject marker search —
            #         empty for a genuinely unmerged branch — and thence to a
            #         {"note": ...} provenance rather than a SHA.
            # Residual, stated plainly: 'status' is still 'already_merged',
            # which the runbooks treat as terminal success, so the phantom-done
            # hole is narrowed, not closed.  Follow-up
            # tkt_0RSHM98C6F78MW4J0SK3S29YZG; single fix point
            # merge_queue.py:5515.
            #
            # Why this task does NOT instead gate _already_merged_is_genuine on
            # branch_is_degenerate: that makes the worker fall THROUGH and
            # merge.  _classify_branch_presence (merge_queue.py:3939) returns
            # None because the ref is present, and `git merge --no-ff
            # <ancestor>` is a no-op ("Already up to date.", rc 0, HEAD
            # unchanged), so merge_to_main's `git rev-parse HEAD`
            # (git_ops.py:9306) reads back that unchanged main HEAD and reports
            # MergeResult(success=True, merge_commit=<unrelated main commit>).
            # That converts today's already_merged/None into a 'done' carrying
            # a real-looking foreign SHA — strictly worse — and burns a
            # head-of-line verify slot on a guaranteed no-op.  Long form lives
            # in the ticket above.
            _degenerate_verdict: bool | None = None

            async def _declined() -> bool:
                """True iff the branch is degenerate → decline the fast path.

                Memoized so the two arms share one scheduler round-trip and
                one verdict.  ``branch_tip_sha=resolved_tip`` hands the probe
                the tip the arm above just tested, so the degeneracy verdict
                and the ancestry/patch-id evidence it gates are computed
                against the SAME observed SHA (review #2) — a warm-lane
                reseed between two independent ref reads cannot split them.
                """
                nonlocal _degenerate_verdict
                if _degenerate_verdict is not None:
                    return _degenerate_verdict
                try:
                    # Derive the id from the branch, as _task_metadata_once
                    # does through bare_queued_branch_id,
                    # NOT from the caller-supplied task_id parameter (review
                    # #6).  merge_request takes task_id and branch as two
                    # independent parameters; keying the metadata off one and
                    # the tip off the other would compare task X's recorded
                    # branch_base_sha against task Y's branch tip, silently
                    # disabling the guard on any mismatched submission.  The
                    # branch is the single source of truth here because it is
                    # what resolved_tip was read from.
                    _degenerate_verdict = await branch_is_degenerate(
                        git_ops_for_scan, full_branch,
                        # `.metadata` only, DISCARDING `.unavailable`:
                        # preserves today's fail-open exactly (a metadata
                        # fault degrades this one guard, not the whole
                        # submission).  Task 4651's periodic writer is the
                        # consumer that will read the flag instead, to tell
                        # "no degeneracy observed" from "degeneracy
                        # unverifiable".  The lane fallback below reads the
                        # same memo and makes the same choice, for the same
                        # reason — neither consumer branches on the flag.
                        (await _task_metadata_once()).metadata,
                        branch_tip_sha=resolved_tip,
                    )
                except Exception:
                    logger.warning(
                        'merge_request: degeneracy probe failed for %s — proceeding '
                        'as non-degenerate',
                        full_branch, exc_info=True,
                    )
                    _degenerate_verdict = False
                return _degenerate_verdict

            if (resolved_tip is not None and await git_ops_for_scan.is_ancestor(
                resolved_tip, orch_config.git.main_branch
            ) and not await _declined()):
                return already_merged_response
            # Rebased-landing backstop (task 2945): a branch whose content
            # landed on main as a rebased/cherry-picked commit is NOT a literal
            # ancestor of main (is_ancestor misses above), yet its work is
            # fully present by patch-id.  patch_content_contained (`git cherry`)
            # catches this dominant landing mode and kills the guaranteed-no-op
            # resubmission at the door — NO enqueue, NO merge_queued event, same
            # already_merged shape as the ancestor arm.  Fail-open: any git
            # error → False → falls through to the normal coalesce/enqueue path.
            if (resolved_tip is not None and await patch_content_contained(
                resolved_tip, orch_config.git.main_branch, git_ops_for_scan
            ) and not await _declined()):
                return already_merged_response

        # Lane resolution (task 4888): `lane` argument > metadata.merge_lane >
        # 'normal'.  The metadata arm is read ONLY when the caller supplied no
        # lane — an explicit argument makes the metadata irrelevant by the
        # precedence rule, so it never triggers a read.  task_metadata returns
        # {} on every failure mode and never raises, so this can degrade a lane
        # to 'normal' but can never fail a submission; its `unavailable` flag
        # rides along so the degradation is reported as
        # lane_source='unavailable' rather than passing for 'default'.
        lane_metadata = (
            None if validated_lane is not None else await _task_metadata_once()
        )
        lane_choice = resolve_merge_lane(
            requested=validated_lane,
            task_metadata=None if lane_metadata is None else lane_metadata.metadata,
            metadata_unavailable=(
                lane_metadata is not None and lane_metadata.unavailable
            ),
        )

        # module_configs_or_empty normalises the post-1405 None sentinel (direct-
        # instantiation configs never call load_config, so _module_configs stays None).
        # See OrchestratorConfig.module_configs_or_empty (config.py) for details.
        module_configs = list(orch_config.module_configs_or_empty.values())
        future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        merge_req = MergeRequest(
            task_id=task_id,
            branch=QueuedBranch.parse(branch, orch_config.git.branch_prefix),
            worktree=Path(worktree),
            pre_rebased=False,
            task_files=None,
            module_configs=module_configs,
            config=orch_config,
            result=future,
            snapshot_tip=resolved_tip,
            retry_failed_only=retry_failed_only,
            lane=lane_choice.lane,
        )

        # Build a live_snapshot provider from the live worker handle so the
        # coalesce gate can reconcile its registry slot against the worker's
        # live snapshot.  This makes merge_request and get_merge_queue read
        # the same source of truth: if a slot's request_id is absent from
        # the snapshot (the request finalized abnormally without releasing
        # the slot), the gate reaps it and dispatches a fresh request instead
        # of silently attaching onto a dead id.
        # _nonblocking_state_response (below) resolves the same worker handle
        # for position/queue_depth via _get_merge_worker; keep both consistent.
        _live_merge_worker = _get_merge_worker(harness)
        live_snapshot = (
            _live_merge_worker.snapshot
            if _live_merge_worker is not None and hasattr(_live_merge_worker, 'snapshot')
            else None
        )

        # De-dup gate: consults the in-memory registry (and optionally the on-disk
        # _merge-* worktree scan via harness.git_ops) before enqueuing.  On coalesce
        # returns immediately with in_flight=True — no future await, no duplicate
        # enqueue.  On dispatch acquires the registry slot and awaits the future
        # exactly as the original enqueue_merge_request path.
        # The payload's single definition is
        # orchestrator/src/orchestrator/verify_evidence.py::workflow_verify_event_data.
        # Task 2411: non-orchestrator submission pathways
        # (/merge-queue, /unblock, /do) vouch here so the merge-skew classifier's I5
        # branch-green fact (merge_disposition._branch_pre_merge_verify_green,
        # keyed by task_id, reads only data['passed']) can source from these
        # too.  verified_green is a caller-supplied vouch — only the caller
        # (which just ran the verification) can know it happened; the server
        # cannot infer it.  base_sha is best-effort/informational only (the
        # classifier ignores it).  event_store is None for a standalone
        # server (no orchestrator wired) — guarded so this degrades to no
        # attribution instead of raising (fail-open, mirrors the git-error
        # None-degrade inside resolve_dispatch_time_merge_base).
        if verified_green and event_store is not None:
            from orchestrator.event_store import (
                EventType,
            )
            from orchestrator.merge_lane import (
                resolve_dispatch_time_merge_base,
            )
            from orchestrator.task_verify_dispatch import LOCAL_RUNNER
            from orchestrator.verify_evidence import (
                TipUnresolved,
                VerifySite,
                workflow_verify_event_data,
            )
            base_sha = (
                await resolve_dispatch_time_merge_base(
                    orch_config.project_root, orch_config.git.main_branch, resolved_tip,
                )
                if resolved_tip is not None
                else None
            )
            if resolved_tip is None:
                logger.warning(
                    'merge_request: no tip resolved for branch %s (task %s); recording the '
                    'verified_green vouch with tip_sha_unresolved',
                    full_branch, task_id,
                )
            event_store.emit(
                EventType.workflow_verify,
                task_id=task_id,
                data=workflow_verify_event_data(
                    True,
                    tip_sha=resolved_tip if resolved_tip is not None else TipUnresolved.BRANCH_UNRESOLVED,
                    base_sha=base_sha,
                    branch=full_branch,
                    result=None,
                    site=VerifySite.MCP_MERGE_REQUEST,
                    runner=LOCAL_RUNNER,
                ),
            )

        # classifier_git_ops: the same harness GitOps handle is reused here so
        # the recency check (resolve_attach_action) can classify the tip relation
        # between req.snapshot_tip and the in-flight entry's snapshot_tip.  When
        # git_ops_for_scan is None (standalone / tests without orchestrator) the
        # classifier is also None and the recency check is a no-op (back-compat).
        # retention: the ring merge_cancel's retire_cancelled_merge_request
        # clears (merge_status no longer reads it) — populates the
        # ring via enqueue_merge_request's _on_finalized callback (dispatch
        # arm) and registers a record_alias entry for coalesced ids.  Always
        # None today (no production path yet assigns
        # harness._terminal_retention — see task 3149), so this call keeps
        # behaving exactly as before until that ring is actually mounted.
        dispatch = await coalesce_or_enqueue_merge_request(
            merge_queue,
            merge_req,
            event_store,
            _registry,
            git_ops=git_ops_for_scan,
            live_snapshot=live_snapshot,
            classifier_git_ops=git_ops_for_scan,
            retention=_get_terminal_retention(harness),
        )

        def _nonblocking_state_response(
            status: str,
            req: Any,
            req_id_override: str | None = None,
        ) -> dict[str, Any]:
            """Build the non-blocking state response shape (§7.1).

            Used by both wait_secs==0 and the wait_secs>0 TimeoutError branch.
            position/queue_depth come from the live worker snapshot matched by
            request_id; falls back to merge_queue.qsize() when no worker is
            reachable (standalone / unit tests that wire a bare asyncio.Queue).
            eta_seconds from the in-flight registry; generation is always 0 in β1.

            ``position`` is ``int | None``.  ``None`` means the live worker
            snapshot was unavailable, i.e. NOBODY COMPUTED A POSITION — render
            it as "unknown", never as front-of-queue.  It is never omitted, so
            a caller keying on it reads that verdict rather than hitting a
            KeyError.  The two branches that fall back to
            ``max(0, queue_depth - 1)`` are not fabrications: the request was
            just enqueued, so "last in a queue of this depth" is an honest
            derivation from a real ``queue_depth``.

            ``lane``/``lane_source`` are the audit echo (task 4888).  They are
            captured from the enclosing call rather than taken as a parameter
            because one ``merge_request`` call resolves exactly ONE lane —
            unlike ``status``/``req``, which genuinely differ between the
            queued and attached call sites.

            ``lane_applied`` says whether that resolution took EFFECT, and is
            what makes the queued/attached difference BRANCHABLE rather than
            merely documented.  True on ``'queued'``: the lane rode the
            enqueued ``MergeRequest``.  False on ``'attached'``: the
            submission coalesced onto an in-flight entry which keeps its own
            lane and is never moved between lanes, so the resolution is
            reported for audit and changes nothing.  Without it the bare word
            ``lane`` invites the natural and wrong reading "the lane my merge
            is in", and an operator's ``lane='high'`` on a hotfix could
            evaporate while the response appeared to confirm it — the same
            silent-loss-of-lane-intent defect this parameter exists to
            remove, one level up.  Derived from ``status`` rather than passed,
            so neither call site can forget it or disagree with it.  Where it
            took effect, ``lane`` is ``req.lane`` as intake left it, which may
            be a lane the queue assigned in place of the submitter's.
            """
            request_id_val = req_id_override if req_id_override is not None else req.request_id
            worker = _get_merge_worker(harness)
            position: int | None = None
            queue_depth: int = merge_queue.qsize()  # type: ignore[union-attr]
            if worker is not None:
                try:
                    snap = worker.snapshot()
                    entries = snap.get('entries', [])
                    queue_depth = snap.get('depth', len(entries))
                    for i, e in enumerate(entries):
                        if e.get('request_id') == req.request_id:
                            position = i
                            break
                    else:
                        position = max(0, queue_depth - 1)
                except Exception as exc:
                    # position stays None: the snapshot is the only source that
                    # could have told us, so reporting any number here would be
                    # inventing one.
                    logger.warning(
                        'Live merge-worker snapshot failed for request_id=%s (%s); '
                        'reporting position as unknown',
                        request_id_val, exc,
                    )
            else:
                # No live worker: queue_depth already holds merge_queue.qsize() from
                # the initialiser above; only position needs to be set.
                position = max(0, queue_depth - 1)
            eta = _registry.eta_seconds(branch) if _registry is not None else None
            lane_applied = status == 'queued'
            reported_lane = req.lane if lane_applied else lane_choice.lane
            return {
                'status': status,
                'request_id': request_id_val,
                'snapshot_tip': req.snapshot_tip,
                'generation': 0,
                'position': position,
                'queue_depth': queue_depth,
                'eta_seconds': eta,
                'lane': reported_lane,
                'lane_source': lane_choice.source,
                'lane_assigned_by': lane_assigned_by(reported_lane),
                'lane_applied': lane_applied,
            }

        if dispatch.rejected:
            # C3/D3: a newer SHA for this branch was submitted while its earlier
            # SHA is IN VERIFY.  The submit gate rejects it structurally
            # (duplicate_in_verify) rather than tearing down the live verify.
            # Envelope aligns with the server's existing {error, code}
            # convention; existing_mr/existing_sha carry the IN-FLIGHT entry's
            # request_id/snapshot_tip (D8) so the caller correlates with the
            # live verify, not the rejected submission.  The hint tells the
            # caller how to proceed: merge_cancel the in-flight entry, then
            # resubmit the newer tip.
            return {
                'error': (
                    f'a newer SHA for {branch} cannot be submitted while its '
                    'earlier SHA is in verify; merge_cancel then resubmit'
                ),
                'code': dispatch.reject_code,
                'existing_mr': dispatch.inflight_request_id,
                'existing_sha': dispatch.existing_sha,
                'verify_age_secs': dispatch.verify_age_secs,
                'hint': 'merge_cancel then resubmit',
            }

        if dispatch.in_flight:
            # Branch already being merged — return 'attached' with the existing
            # entry's request_id (D8) so the caller can correlate with the entry,
            # not the coalesced submission.  The 'in_flight' response is retired
            # (β8 Open Q5): no skill or surviving test reads status=='in_flight'.
            base = _nonblocking_state_response(
                'attached', merge_req,
                req_id_override=dispatch.inflight_request_id,
            )
            base['inflight_task_id'] = dispatch.inflight_task_id
            # task 3148: disclose WHICH handle this attach can be polled by,
            # rather than leaving the caller to re-derive it from prose.  The
            # disk-scan (source='worktree') arm registers no retention alias and
            # no waiter — the _waiters registration below is AFTER this early
            # return — so on that arm `request_id` is the submitting request's
            # own never-enqueued id and merge_status on it resolves 'no_record'.
            # Derived from the handles actually present rather than from
            # `source`, so this stays correct if a future arm gains or loses
            # alias registration, and so the legacy registry entry (no
            # request_id, but a perfectly good task_id) is routed to the handle
            # it does have instead of being written off as unpollable.
            base['source'] = dispatch.source
            base['inflight_request_id'] = dispatch.inflight_request_id
            if dispatch.inflight_request_id is not None:
                # req_id_override above already put this id in base['request_id'].
                base['poll_by'] = 'request_id'
            elif dispatch.inflight_task_id is not None:
                # merge_status accepts task_id (D10); base['request_id'] here is
                # the submitting call's own id and is NOT a handle.
                base['poll_by'] = 'task_id'
            else:
                base['poll_by'] = 'branch'
            # Shorthand: "some handle naming the in-flight merge is present".
            base['pollable'] = base['poll_by'] != 'branch'
            return base

        # Register durable-intent waiter record (β1 D2/I5).
        # shield(future) means cancelling the merge_request coroutine (MCP
        # disconnect) no longer cancels req.result — _request_abandoned fires
        # only for explicit merge_cancel (β2).
        _waiters[merge_req.request_id] = WaiterRecord(
            request_id=merge_req.request_id,
            future=future,
            source='mcp',
            submitted_tip=merge_req.snapshot_tip,
            # ε: branch/task_id let merge_cancel drive per-branch retirement
            # (slot release + worktree reap) from a request_id alone.
            branch=merge_req.branch.bare_id,
            task_id=merge_req.task_id,
        )
        future.add_done_callback(
            lambda _f: _waiters.pop(merge_req.request_id, None)
        )

        # Non-positive / None → immediate non-blocking return — 'queued' shape.
        # Handles: wait_secs==0 (default), and the retired None sentinel.
        if not wait_secs:
            return _nonblocking_state_response('queued', merge_req)

        # wait_secs > 0: bounded wait — clamp to _MAX_WAIT_SECS (module constant,
        # tests monkeypatch to a small value like 0.1 s to exercise this path fast).
        # asyncio.shield(future) decouples req.result from the tool coroutine's
        # cancellation: a wait_for timeout cancels only the outer shield wrapper,
        # leaving req.result alive.  On timeout return the non-terminal 'queued'
        # shape so the caller can poll (PRD I1/Open Q4).
        clamp = min(max(wait_secs, 0), _MAX_WAIT_SECS)
        try:
            outcome = await asyncio.wait_for(asyncio.shield(future), clamp)
        except TimeoutError:
            return _nonblocking_state_response('queued', merge_req)
        # Resolved within clamp → fall through to terminal outcome shape below.
        # 'commit' (outcome.merge_sha) is included for shape convergence with the
        # fast-path already_merged response.  It is None for most statuses and for
        # the worker-produced already_merged case (neither the merge-marker path
        # nor the ancestry short-circuit that a degenerate branch takes returns a
        # SHA); it is non-None for 'done' and 'done_wip_recovery' where main was
        # advanced.
        result: dict[str, Any] = {
            'status': outcome.status,
            'request_id': merge_req.request_id,
            'reason': outcome.reason,
            'conflict_details': outcome.conflict_details,
            'push_status': outcome.push_status,
            'commit': outcome.merge_sha,
        }
        if outcome.failure_diagnostic is not None:
            result['failure_diagnostic'] = outcome.failure_diagnostic
        if outcome.superseded_by is not None:
            result['superseded_by'] = outcome.superseded_by
        return result

    @mcp.tool()
    async def clear_verify_host_quarantine(host: str) -> dict[str, Any]:
        """Return a benched remote verify host to this orchestrator's verify pool.

        The operator clear for a host the merge worker benched (task 6565,
        design D6): an unreachable ('ru') or gate-skew ('skew') bench —
        including a STICKY skew bench, which is never re-admitted
        automatically — or a verdict-divergence quarantine.  It does not probe
        the host first; use it once the cause is fixed.  A PARKED slot is still
        freed only after a clean probe that no stale verify runs there.  The
        open unreachability and skew L1s for the host are resolved.

        Returns ``{host, cleared, quarantine_class, was_sticky}`` plus
        ``reason`` when nothing was cleared (no orchestrator, no merge worker,
        an unknown or un-benched host, or a PARKED slot not yet clean).
        """
        if harness is None:
            return {
                'host': host, 'cleared': False,
                'reason': 'No orchestrator harness wired in — running in standalone mode',
            }
        return await harness.clear_verify_host_quarantine(host)

    @mcp.tool()
    async def release_workflow(
        task_id: str,
        timeout_secs: int = 30,
    ) -> dict[str, Any]:
        """Soft-cancel an active workflow for ``task_id``.

        Use this when you have completed a task out-of-band (typical: marked
        it ``done`` via a manual merge in /unblock) and want the orchestrator
        to stop processing it.  The workflow re-reads task status and exits
        ``DONE`` if terminal, ``REQUEUED`` otherwise — never creates new
        escalations as a result of this call.

        Once no workflow slot is live, if the task is still ``in-progress``
        (the typical /unblock shape: an escalated task whose agent was paused)
        it is parked as ``blocked``.  This applies **whether or not a slot was
        registered when the call started**: an orphaned ``in-progress`` task
        whose lane was already reaped — ``was_active`` False — is parked too,
        and is in fact the shape most in need of the hold, since nothing else
        is stopping the scheduler from re-dispatching it.  ``blocked`` is the
        reaper-immune holding state — it stops the orchestrator from
        re-dispatching the task AND protects the worktree from the stranded-
        in-progress reconciliation sweep while the human finishes the work.
        From ``blocked`` the final ``set_task_status('done')`` after merge is
        the normal blocked→done transition.

        Returns:
            ``{released, was_active, slot_cleared, parked}``
            - ``was_active``: True if a workflow slot was registered when
              the call started.  False does NOT mean "nothing happened" — the
              park below still applies.
            - ``released``: True if ``cancel_workflow`` accepted the request.
            - ``slot_cleared``: True if no slot is live by the end of the call
              (either it finished within ``timeout_secs``, or there was never
              one to begin with).  False also covers a slot the scheduler
              dispatched while this call was in flight.
            - ``parked``: the status the task was parked into (``'blocked'``),
              or ``None`` if no park occurred.  ``None`` means exactly one of:
              a slot was still active at the deadline, the task was not at
              ``in-progress`` (already terminal, parked elsewhere, or the
              status read failed), or the scheduler dispatched a fresh
              workflow while the status was being read (``slot_cleared`` comes
              back False in that case too).  Callers should CONFIRM the park by
              reading this field rather than assuming it.
        """
        if harness is None:
            return {
                'released': False, 'was_active': False, 'slot_cleared': False,
                # Every return path must satisfy the documented shape — callers
                # are told to read `parked` unconditionally, so a standalone
                # server must hand back an explicit None, not a missing key.
                'parked': None,
                'error': 'No orchestrator harness wired in — running in standalone mode',
            }
        was_active = harness.is_workflow_active(task_id)
        released = harness.cancel_workflow(task_id)
        # No early-return on `not was_active`: an orphaned task (lane already
        # reaped, no slot registered, row still 'in-progress') is exactly the
        # shape that most needs the park below.  Falling through costs nothing
        # — with no slot the wait loop's condition is false on its first
        # evaluation, so it never sleeps, `slot_cleared` computes True and
        # `released` stays False: the same values the old early-return
        # hardcoded, minus the skipped park.
        # Wait up to timeout_secs for the slot to clear
        loop = asyncio.get_event_loop()
        deadline = loop.time() + max(0, int(timeout_secs))
        while harness.is_workflow_active(task_id):
            if loop.time() >= deadline:
                break
            await asyncio.sleep(0.5)
        slot_cleared = not harness.is_workflow_active(task_id)

        # Park the task in a reaper-immune status once the slot has cleared.
        # Only when the slot is gone (a still-live slot is already reaper-safe
        # via dispatch-table membership; parking it would race the workflow).
        # An escalated /unblock task sits at 'in-progress' with an open L1
        # while the human works; without this, release_workflow clears the
        # only sweep protection (dispatch-table membership via scheduler.release)
        # without changing the persisted status, leaving the worktree exposed
        # to the stranded-in-progress reaper.  'blocked' is the existing
        # sweep-immune state (symmetric with the already-safe blocked-task path)
        # and won't trip park-stop (threshold is 15 blocked-transitions/hour).
        parked = None
        if not harness.is_workflow_active(task_id):
            cur = await harness.scheduler.get_status(task_id)
            if cur == 'in-progress':
                if harness.is_workflow_active(task_id):
                    # Re-check liveness AFTER the status read.  `get_status` is
                    # an MCP round-trip that yields the event loop, and the
                    # Harness runs on that same loop, so the scheduler is free
                    # to dispatch task_id behind the guard above: _run_slot
                    # registers a cancel event (and calls
                    # scheduler.clear_workflow_cancel, which would wipe the
                    # grace stamp below).  The no-slot arm makes this
                    # materially more likely than before — a task with no slot
                    # is precisely the one the scheduler may pick up on its
                    # next tick.  Parking here would write 'blocked' out from
                    # under a live agent while still reporting
                    # slot_cleared/parked as though the caller owned the task,
                    # which is exactly how both /unblock skills read this
                    # result.  Report the live slot instead and park nothing.
                    slot_cleared = False
                else:
                    if not released:
                        # No slot existed, so Harness.cancel_workflow returned False on its
                        # `event is None` arm without reaching note_workflow_cancelled — this
                        # park would land with ZERO grace and the scheduler's
                        # _phase_redispatch_stranded_blocked phase would flip it back to
                        # 'pending' within one 15 s idle tick.  Stamp it here so the orphan
                        # park gets the same _RECONCILE_CANCEL_GRACE_S window a slot-cancel
                        # park gets.  Sync call — note_workflow_cancelled is a plain `def`.
                        # Guarded on `not released`: on the slot-cancel arm cancel_workflow
                        # already stamped, and re-stamping would re-anchor that window.
                        # Must precede the write below — the scheduler tick can observe the
                        # 'blocked' row the instant it is persisted.
                        #
                        # Known asymmetry, deliberately left alone (out of scope): the
                        # slot-cancel arm's stamp is anchored at cancel_workflow time and
                        # never re-anchored, so a slot that takes ~25 s to exit parks with
                        # only ~5 s of _RECONCILE_CANCEL_GRACE_S left.  Extending it here
                        # would silently change the slot-cancel path's timing.  The durable
                        # protection for a long human /unblock session is the
                        # pending-escalation gate in
                        # Scheduler._phase_redispatch_stranded_blocked, NOT this 30 s
                        # stamp — a caller that resolves the escalation before finishing
                        # the merge loses the hold on BOTH arms.
                        harness.scheduler.note_workflow_cancelled(task_id)
                    await harness.scheduler.set_task_status(task_id, 'blocked')
                    parked = 'blocked'

        return {
            'released': released,
            'was_active': was_active,
            'slot_cleared': slot_cleared,
            'parked': parked,
        }

    @mcp.tool()
    async def unhalt_merge_queue(reason: str) -> dict[str, Any]:
        """Force-unhalt the orchestrator merge queue when a halt was orphaned.

        REFUSES to act if the halt has an active owning escalation — for those,
        use resolve_issue(escalation_id, resolution).  Use this tool only when
        get_merge_halt_status reports halted=True with owner_esc_id=None or a
        stale owner_esc_id whose escalation no longer exists / is already
        resolved.
        """
        if harness is None:
            return {
                'unhalted': False,
                'error': 'escalation server running standalone — no harness wired',
            }
        if not reason or not reason.strip():
            return {'unhalted': False, 'error': 'reason is required for audit'}
        return harness.force_unhalt_merge_queue(reason.strip())

    @mcp.tool()
    async def halt_merge_queue(reason: str) -> dict[str, Any]:
        """Operator-initiated halt of the orchestrator merge queue.

        Pauses the merger (no new merge requests are taken) AND terminates the
        post-merge verify currently running, re-queuing that merge so it
        re-verifies once the queue is un-halted.  Reversed by unhalt_merge_queue.

        Operator-only: this tool appears in no agent role's allow-list, so
        autonomous orchestrator agents cannot call it.  The halt is in-memory and
        transient — a process restart clears it (a fresh process starts
        un-halted).  ``reason`` is required for audit.
        """
        if harness is None:
            return {
                'halted': False,
                'error': 'escalation server running standalone — no harness wired',
            }
        if not reason or not reason.strip():
            return {'halted': False, 'error': 'reason is required for audit'}
        return harness.halt_merge_queue(reason.strip())

    @mcp.tool()
    def get_merge_halt_status() -> dict[str, Any]:
        """Inspect the orchestrator merge queue's halt state."""
        if harness is None:
            return {'wired': False, 'error': 'escalation server running standalone'}
        return harness.get_merge_halt_status()

    @mcp.tool()
    def get_task_runtime_state() -> dict[str, Any]:
        """Live per-task runtime snapshot, projected to the shared wire contract.

        Delegates to ``harness.task_runtime_snapshot()`` (task alpha, task
        2634) and projects each duck-typed entry into
        ``shared.task_runtime_state.TaskRuntimeEntry`` — read as attributes
        (no static ``orchestrator`` import, matching ``merge_request``'s
        reverse-dep discipline) so this works against both the real
        ``orchestrator.task_runtime.TaskRuntimeState`` and a test stub alike.
        A per-task artifact read failure is carried through unmodified
        (``loops``/``attempts``/``phase``/``started`` stay ``None`` plus a
        non-empty ``error`` — never coerced to a fabricated honest-looking
        value). A task whose ``phase``/``lane_state`` falls outside the wire
        model's ``Literal`` vocabulary (see ``_project_task_runtime_entry``)
        degrades the same way — that one task reports an honest error entry
        instead of a ``ValidationError`` failing the whole snapshot.
        Standalone (no harness wired) returns the model's legible empty
        envelope, never raises. This server always emits ``offline: False``;
        the dashboard synthesizes ``True`` client-side when this server
        itself is unreachable.
        """
        if harness is None:
            return TaskRuntimeSnapshot().model_dump(mode='json')
        states = harness.task_runtime_snapshot()
        entries = [_project_task_runtime_entry(s) for s in states]
        return TaskRuntimeSnapshot(offline=False, tasks=entries).model_dump(mode='json')

    @mcp.tool()
    def get_merge_queue() -> dict[str, Any]:
        """Return a live read-only snapshot of the merge worker's queue/pipeline state.

        Shows all in-flight and queued merge requests: entries that are queued
        (waiting for the merger), merging (merger is building a merge commit),
        awaiting_verify (waiting in the verifier queue), verifying (active
        verification), gate_reverify (re-verifying after a rebase), or
        finalizing (CAS-advancing main).

        This snapshot captures the blind spot missed by runs.db-events: a
        genuinely-queued entry with no _merge-* worktree and no merge events.
        A request still waiting for the merger whose outcome is already decided
        (resolved or cancelled) is never listed.
        """
        if merge_queue is None:
            return {'error': 'Merge queue not available — orchestrator not running'}
        worker = _get_merge_worker(harness)
        if worker is None or not hasattr(worker, 'snapshot'):
            return {'error': 'Merge worker not available'}
        return worker.snapshot()

    @mcp.tool()
    async def resume_scheduler(reason: str) -> dict[str, Any]:
        """Resume a paused orchestrator scheduler in-process (no restart).

        The scheduler park-stops (or cost-ceiling / EWA-trips) by setting an
        in-memory pause that ALSO persists to runs.db, so the pause survives
        restarts.  This clears both: dispatch resumes on the next idle tick
        (~15s), no restart needed.

        Normally you resolve the scheduler-pause L1 instead — that now
        auto-resumes the scheduler.  Use this tool for the orphan case: the
        pause has no open escalation (it was dismissed, or filing failed), or
        you need to force a resume directly.  Idempotent; ``reason`` is
        required for audit.

        Returns ``{resumed, was_paused, prior_reason, reason}`` (or an
        ``error`` when the server is running standalone with no harness wired).
        """
        if harness is None:
            return {
                'resumed': False,
                'error': 'escalation server running standalone — no harness wired',
            }
        if not reason or not reason.strip():
            return {'resumed': False, 'error': 'reason is required for audit'}
        return await harness.force_resume_scheduler(reason.strip())

    @mcp.tool()
    async def halt_scheduler(reason: str) -> dict[str, Any]:
        """Operator-initiated halt of the orchestrator scheduler.

        Stops the scheduler from dispatching new tasks (acquire_next() returns
        None) and persists the pause to runs.db, so the halt survives a restart.

        Unlike an automatic park-stop / cost-ceiling / EWA trip, this does NOT
        file an auto-resumable scheduler-pause L1: notifying the operator of their
        own deliberate halt is noise, and an auto-watcher resolving that L1 would
        silently undo the halt.  Reversed by resume_scheduler.

        Operator-only: this tool appears in no agent role's allow-list, so
        autonomous orchestrator agents cannot call it.  ``reason`` is required for
        audit.  Returns ``{halted, was_paused, prior_reason, reason}`` (or an
        ``error`` when the server is running standalone with no harness wired).
        """
        if harness is None:
            return {
                'halted': False,
                'error': 'escalation server running standalone — no harness wired',
            }
        if not reason or not reason.strip():
            return {'halted': False, 'error': 'reason is required for audit'}
        return await harness.force_halt_scheduler(reason.strip())

    @mcp.tool()
    async def reload_config() -> dict[str, Any]:
        """Operator-initiated hot-reload of the orchestrator's config file.

        Operator-only: this tool appears in no agent role's allow-list, so
        autonomous orchestrator agents cannot call it (I8).

        Takes NO arguments — always re-reads the orchestrator process's own
        ORCH_CONFIG_PATH, so a reload can never retarget the orchestrator at a
        different project (extends the cross-project-execution safeguard).

        What actually hot-applies is limited to the green-tier config allowlist
        (plans/config-hot-reload-prd.md §Allowlist); fields outside it are
        reported under ``restart_required`` — the edit was accepted but takes no
        effect until the orchestrator restarts.  A truthy ``reloaded`` does NOT
        mean every change took effect: always inspect the returned ``applied``
        and ``restart_required`` dispositions rather than just the top-level
        flag (I6).

        Returns the harness's report verbatim: ``{reloaded, config_path,
        applied, restart_required, unchanged, error}`` (or a standalone ``error``
        when the server is running with no harness wired).
        """
        if harness is None:
            return {
                'reloaded': False,
                'error': 'escalation server running standalone — no harness wired',
            }
        return await harness.reload_config()

    # --- Cited-SHA resolution (task 5751) ---

    @mcp.tool()
    async def resolve_escalation_shas(escalation_id: str) -> dict[str, Any]:
        """Resolve the commit SHAs an escalation cites to the commits they landed as on main.

        Scans the record's ``summary``, ``detail`` and each ``evidence``
        entry's ``observation`` for 7-40 hex SHA tokens and maps each one a
        rebase orphaned to its landed twin on main (patch-id first, then a
        unique exact subject; never a guess).  Returns ``{escalation_id,
        resolved_shas: [{cited, landed, subject, method}], failed_shas:
        [{cited, error}], skipped_shas}``, all in cited order.

        Tokens are first checked against git's object store: a token naming
        no commit (a UUID segment, a digit run, a hash) is dropped and never
        counts against
        ``escalation/src/escalation/sha_citations.py::MAX_CITED_SHAS_RESOLVED``.
        ``skipped_shas`` lists the commit-naming tokens past that cap, never
        looked up.  ``failed_shas`` lists the tokens git could not answer
        for (project_root is not a git repository, the main branch is
        unknown, a git process crashed): a fault, so nothing may be
        concluded about those tokens.  When git cannot check the tokens at
        all, every token counts against the cap: the first ones are failed
        and the rest skipped.  A looked-up token in neither
        ``resolved_shas`` nor ``failed_shas`` is already on main or has no
        twin.

        Read-only: the record is never rewritten, and ``get_escalation`` /
        ``get_task_escalations`` are unchanged — they still show the SHAs as
        filed.  An unknown id returns ``{error}`` naming it; a standalone
        server (no harness wired) returns ``{'error': 'no git authority
        wired'}``.
        """
        git_ops = getattr(harness, 'git_ops', None)
        if git_ops is None:
            return {'error': 'no git authority wired'}
        esc = await asyncio.to_thread(queue.get, escalation_id)
        if esc is None:
            return {'error': f'Escalation {escalation_id} not found'}
        citations = await resolve_cited_shas(esc, git_ops)
        return {
            'escalation_id': esc.id,
            'resolved_shas': list(citations.resolved),
            'failed_shas': list(citations.failed),
            'skipped_shas': list(citations.skipped),
        }

    # --- Interactive warm-worktree tools (PRD β / task 2011) ---

    @mcp.tool()
    async def claim_warm_worktree(
        slug: str, project_root: str, *, start_ref: str | None = None,
    ) -> dict[str, Any]:
        """Claim an isolated interactive warm-worktree (PRD β, task 2011).

        Thin closure over :meth:`GitOps.create_interactive_worktree` (task α,
        2010) for out-of-process interactive callers (/do, /warm, the
        integration gate) that cannot reach ``harness.git_ops`` directly.
        Mints a fresh worktree in the ``_iact-*`` band on branch
        ``task/<slug>``, CoW-seeding its build cache when possible.

        *project_root* is validated against this server's wired
        ``harness.git_ops.project_root`` (resolved-path equality) — it is a
        defensive guard, NOT a routing key: this server always serves exactly
        one project, so a mismatch means the caller is talking to the wrong
        escalation MCP endpoint.

        Returns ``{path, branch, warm, base_ref}`` on success. ``path`` is an
        absolute string (not a ``Path``). ``warm=False`` is a fail-soft
        SUCCESS — the CoW seed faulted but the worktree is still usable; it
        is never surfaced as an error.

        On failure returns ``{error, reason}`` instead of raising — callers
        should surface ``error`` and, for ``reason='interactive_worktree_limit'``,
        fall back to a cold worktree/clone rather than retrying immediately.
        ``reason`` is one of: ``'interactive_worktree_limit'`` (the _iact-*
        cap is reached — free a slot and retry), ``'invalid_slug'`` (slug
        fails the safe-charset validation), ``'git_failure'`` (start_ref/main
        failed to resolve, or ``git worktree add`` failed).  A standalone
        server (no harness wired) or a ``project_root`` mismatch returns
        ``{error}`` with no ``reason`` key.
        """
        if harness is None or getattr(harness, 'git_ops', None) is None:
            return {'error': 'escalation server running standalone — no harness wired'}
        mismatch = _require_matching_project_root(
            Path(harness.git_ops.project_root), project_root,
        )
        if mismatch is not None:
            return {'error': mismatch}

        # Runtime-only reverse import: orchestrator depends on escalation, not
        # vice versa (mirrors merge_request's lazy orchestrator.merge_lane
        # import above).
        from orchestrator.git_ops import (
            InteractiveWorktreeLimitError,
        )

        try:
            info = await harness.git_ops.create_interactive_worktree(
                slug, start_ref=start_ref,
            )
        except InteractiveWorktreeLimitError as e:
            return {'error': str(e), 'reason': 'interactive_worktree_limit'}
        except ValueError as e:
            return {'error': str(e), 'reason': 'invalid_slug'}
        except RuntimeError as e:
            return {'error': str(e), 'reason': 'git_failure'}

        return {
            'path': str(info.path),
            'branch': info.branch,
            'warm': info.warm,
            'base_ref': info.base_ref,
        }

    @mcp.tool()
    async def release_warm_worktree(path_or_branch: str, project_root: str) -> dict[str, Any]:
        """Release an interactive warm-worktree claimed via claim_warm_worktree.

        *path_or_branch* accepts either shape claim_warm_worktree returned: an
        absolute worktree ``path``, or the ``task/<slug>`` ``branch`` name
        (bare ``<slug>`` is also accepted). An existing directory, or any
        absolute path (even one already removed — the idempotent second-call
        case), is treated as path-mode; anything else is treated as
        branch-mode. In path-mode, the branch is read from the worktree's
        ``.task/interactive.json`` stamp when present and parseable, else
        derived from the path's basename — a truncated/corrupt stamp never
        raises, it just falls back to the basename derivation.

        *project_root* is validated exactly like claim_warm_worktree's guard.

        Runs ``git worktree remove --force`` + ``git worktree prune``
        directly (task α added no removal primitive, and
        ``GitOps.release_warm_lane`` is unusable here — it mutates
        WarmLanePool, violating isolation invariant I1: interactive
        worktrees never touch the dispatch/speculation pools).

        Returns ``{removed, path, branch, branch_pruned}``, plus an optional
        ``detail`` key holding the ``git worktree remove`` stderr whenever
        ``removed`` is False and git reported something — lets a caller
        distinguish an idempotent already-gone target from a genuine removal
        failure (locked worktree, permission, ...).  ``removed`` is False
        (not an error) when the target was already gone — idempotent, safe
        to call from a session-end hook after the δ reaper already cleaned
        up.  A standalone server or a ``project_root`` mismatch returns
        ``{error}`` instead, and removes nothing.

        After removal, ``branch`` is deleted (``git branch -D``) — and
        ``branch_pruned`` set True — only when its tip is an ancestor of
        (already merged into) ``main``; an unmerged branch is left in place
        so its commits are never lost.  ``branch_pruned`` is False whenever
        the branch is unmerged, already gone, or removal itself did nothing.
        """
        if harness is None or getattr(harness, 'git_ops', None) is None:
            return {'error': 'escalation server running standalone — no harness wired'}
        mismatch = _require_matching_project_root(
            Path(harness.git_ops.project_root), project_root,
        )
        if mismatch is not None:
            return {'error': mismatch}

        gops = harness.git_ops
        candidate = Path(path_or_branch)
        # Path-mode covers both a still-live worktree directory AND an
        # already-removed one referenced by its (necessarily absolute)
        # claimed path — the idempotent second-release case. Keying off
        # shape (absolute / exists) rather than is_dir() alone keeps the
        # returned path/branch meaningful instead of silently falling
        # through to branch-mode and treating the whole path string as a
        # branch slug.
        if candidate.is_absolute() or candidate.exists():
            path = candidate.resolve()
            branch = None
            stamp_path = path / '.task' / 'interactive.json'
            if stamp_path.exists():
                try:
                    branch = json.loads(stamp_path.read_text())['branch']
                except (json.JSONDecodeError, KeyError, OSError):
                    # Truncated/corrupt stamp (e.g. a crash mid-write) — fall
                    # back to the basename derivation below rather than
                    # raising out of a documented never-raise verb.
                    branch = None
            if branch is None:
                branch = (
                    f'{gops.config.branch_prefix}'
                    f'{path.name.removeprefix(gops.config.iact_prefix)}'
                )
        else:
            branch = canonical_queued_branch_name(path_or_branch, gops.config.branch_prefix)
            slug = bare_queued_branch_id(path_or_branch, gops.config.branch_prefix)
            path = gops.worktree_base / f'{gops.config.iact_prefix}{slug}'

        # Runtime-only reverse import — mirrors claim_warm_worktree above.
        from orchestrator.git_ops import _run

        rc, _, remove_stderr = await _run(
            ['git', 'worktree', 'remove', '--force', str(path)], cwd=gops.project_root,
        )
        await _run(['git', 'worktree', 'prune'], cwd=gops.project_root)
        removed = rc == 0

        # Prune-if-merged: only delete branch once its tip is confirmed an
        # ancestor of main — an unmerged branch's commits must never be lost.
        branch_pruned = False
        sha = await gops.resolve_branch_sha(branch)
        if sha is not None and await gops.is_ancestor(sha, gops.config.main_branch):
            rc_del, _, _ = await _run(['git', 'branch', '-D', branch], cwd=gops.project_root)
            branch_pruned = rc_del == 0

        result: dict[str, Any] = {
            'removed': removed,
            'path': str(path),
            'branch': branch,
            'branch_pruned': branch_pruned,
        }
        if not removed and remove_stderr.strip():
            # Present only on removal failure — its text is what lets a
            # caller tell an idempotent already-gone target apart from a
            # genuine failure (locked worktree, permission, ...); the
            # removed=False contract itself is unchanged.
            result['detail'] = remove_stderr.strip()
        return result

    # ── merge_status — read-only lifecycle probe (PRD α3 / task 1630) ──────────

    def _map_live_state(raw: str) -> MergeState | str:
        """Map a live snapshot state to the public merge_status vocabulary.

        Recognised raws are coerced to ``shared.merge_state.MergeState``.  The
        trailing passthrough is DELIBERATE and is why merge_status cannot
        promise a MergeState instance unconditionally: an unrecognised worker
        state is forward-compatible fail-open, and turning it into a hard
        ``MergeState(raw)`` would raise ValueError on a read-only probe path.
        Task 4887 owns merge_status's degradation semantics.
        """
        if raw == 'queued':
            return MergeState.queued
        if raw in ('merging', 'awaiting_host', 'awaiting_verify', 'verifying'):
            return MergeState.verifying
        if raw == 'gate_reverify':
            return MergeState.gate
        if raw == 'finalizing':
            return MergeState.finalizing
        return raw  # pass through unknown states unchanged (see docstring)

    def _live_answer(key: _PollKey) -> MergeStatusAnswer | None:
        worker = _get_merge_worker(harness)
        if worker is None or not hasattr(worker, 'snapshot'):
            return None
        try:
            matches = [
                e for e in worker.snapshot().get('entries', [])
                if e.get('waiter_alive', True)
                and key.matches(e.get('request_id'), e.get('branch'), e.get('task_id'))
            ]
            if not matches:
                return None
            entry = max(matches, key=lambda e: e.get('enqueued_at', 0))
            state = _map_live_state(entry['state'])
        except Exception as exc:
            logger.warning('merge_status: snapshot() failed', exc_info=True)
            raise _ProbeFailed(MergeStatusSource.live) from exc
        eta = None
        if _registry is not None:
            with contextlib.suppress(Exception):
                eta = _registry.eta_seconds(entry['branch'])
        return MergeStatusAnswer.outcome(
            source=MergeStatusSource.live,
            fields={
                'state': state,
                'request_id': entry.get('request_id'),
                'position': entry.get('position'),
                'enqueued_at': entry.get('enqueued_at'),
                'eta_seconds': eta,
                'lane': entry.get('lane'),
            },
        )

    def _current_run_answer(key: _PollKey) -> MergeStatusAnswer | None:
        if event_store is None:
            return None
        try:
            row = event_store.latest_merge_finalized(
                request_id=key.request_id, branch=key.branch, task_id=key.task_id,
                fire_safe=False,
            )
            if row is None and key.request_id is not None:
                row = event_store.merge_finalized_absorbing(key.request_id, fire_safe=False)
        except Exception as exc:
            logger.warning('merge_status: event store (current run) read failed', exc_info=True)
            raise _ProbeFailed(MergeStatusSource.event_store) from exc
        if row is None:
            return None
        if not row['is_current_run']:
            raise ValueError(
                f"D2: the current-run tier read run {row['run_id']!r}'s row for {key}"
            )
        fields: dict[str, Any] = {
            'state': map_terminal_state(row['state']),
            'request_id': row['request_id'],
            'outcome': row['state'],
            'finished_at': row['finished_at'],
        }
        for name in ('merge_sha', 'superseded_by', 'reason'):
            if row.get(name) is not None:
                fields[name] = row[name]
        return MergeStatusAnswer.outcome(source=MergeStatusSource.event_store, fields=fields)

    async def _git_verdict(key: _PollKey) -> git_authority.GitAuthorityVerdict | None:
        git_ops = getattr(harness, 'git_ops', None) if harness is not None else None
        if git_ops is None or orch_config is None or key.landing_key is None:
            return None
        return await git_authority.probe_landing(
            git_ops, key.landing_key, orch_config=orch_config, harness=harness,
        )

    def _journal_entry(key: _PollKey) -> PersistedMergeRequest | None:
        journal = _get_merge_journal(harness)
        if journal is None:
            return None
        try:
            entries = journal.load()
        except Exception as exc:
            logger.warning('merge_status: merge journal load() failed', exc_info=True)
            raise _ProbeFailed(MergeStatusSource.journal) from exc
        matches = [e for e in entries if key.matches(e.request_id, e.branch, e.task_id)]
        return max(matches, key=lambda e: e.enqueued_at) if matches else None

    def _durable_history(key: _PollKey) -> _HistoryRead:
        if event_store is None:
            return _HistoryRead.found(None)
        try:
            row = event_store.latest_merge_finalized(
                request_id=key.request_id, branch=key.branch, task_id=key.task_id,
                cross_run=True, fire_safe=False,
            )
            if row is None and key.request_id is not None:
                row = event_store.merge_finalized_absorbing(
                    key.request_id, cross_run=True, fire_safe=False,
                )
            if row is not None:
                return _HistoryRead.found(_DurableHistory(row, MergeReason.prior_run_terminal))
            if key.request_id is not None:
                members = event_store.merge_finalized_superseded_by(
                    key.request_id, cross_run=True, fire_safe=False,
                )
                if members:
                    return _HistoryRead.found(
                        _DurableHistory(members[-1], MergeReason.coalesce_train_id),
                    )
            return _HistoryRead.found(None)
        except Exception:
            logger.warning('merge_status: event store (cross run) read failed', exc_info=True)
            return _HistoryRead.failure()

    async def _walk_durable(key: _PollKey, history_read: _HistoryRead) -> MergeStatusAnswer:
        current = _current_run_answer(key)
        if current is not None:
            return current
        verdict = await _git_verdict(key)
        outcome = verdict.outcome if verdict is not None else None
        if outcome is git_authority.GitAuthorityOutcome.probe_failed:
            raise _ProbeFailed(MergeStatusSource.git)
        if (verdict is not None and verdict.merge_sha is not None
                and outcome is git_authority.GitAuthorityOutcome.found_on_main):
            return MergeStatusAnswer.outcome(
                source=MergeStatusSource.git,
                fields=git_authority.found_on_main_response(key.request_id, verdict.merge_sha),
            )

        def reason(own: MergeReason) -> MergeReason:
            if outcome is git_authority.GitAuthorityOutcome.landed_unconfirmed:
                return MergeReason.landing_unattributable
            return own

        entry = _journal_entry(key)
        if entry is not None:
            return MergeStatusAnswer.epistemic(
                MergeState.journaled, reason(MergeReason.journaled_not_live),
                entry.request_id, fields={'enqueued_at': entry.enqueued_at},
            )
        history = history_read.history_or_probe_failure()
        if history is not None:
            return MergeStatusAnswer.epistemic(
                MergeState.stale_record, reason(history.reason), key.request_id,
            )
        return MergeStatusAnswer.epistemic(
            MergeState.no_record, reason(MergeReason.never_submitted), key.request_id,
        )

    async def _resolve(key: _PollKey) -> MergeStatusAnswer:
        """Walk the tiers, live first; the first probe that raises ends it as unknown."""
        history_read = _durable_history(key)
        try:
            answer = _live_answer(key) or await _walk_durable(key, history_read)
        except _ProbeFailed as failure:
            answer = failure.answer_for(key)
        return answer.with_last_outcome(history_read.last_outcome())

    @mcp.tool()
    async def merge_status(
        request_id: str | None = None,
        branch: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the current merge state for a merge request.

        Accepts one of: request_id (authoritative), branch (most-recent; bare
        or carrying ``orch_config.git.branch_prefix``, matched literally when
        no ``orch_config`` is attached), or task_id (most-recent).  Tiers, by
        strength of claim
        (``plans/merge-status-durable-non-landed-prd.md`` D5):

            live snapshot → event store (this run) → git authority
            → durable journal → event store (prior runs) → no_record

        The first tier that answers wins; the first probe that RAISES ends the
        walk as ``unknown`` with ``source`` naming that tier.  The prior-run
        history is read once, up front, for ``last_outcome``; if that read
        fails it ends the walk only on reaching its own tier, and
        ``last_outcome`` is None.  The git tier
        only consumes ``escalation/src/escalation/git_authority.py::probe_landing``'s
        verdict and needs a branch or task_id plus ``harness.git_ops`` and
        ``orch_config``.  The newest durable row of ANY run is attached to every
        answer as ``last_outcome`` (D4).

        The response shape, its ``source``/``reason``/``hint`` vocabulary and
        the invariants every answer is checked against live in
        ``escalation/src/escalation/merge_status_answer.py``.  A breached
        invariant raises ValueError naming it: a server defect, surfaced as a
        tool error, never dressed up as an answer.
        """
        if request_id is None and branch is None and task_id is None:
            return {'error': 'At least one of request_id, branch, or task_id is required'}

        key = _PollKey.parse(
            request_id=request_id, branch=branch, task_id=task_id,
            branch_prefix=orch_config.git.branch_prefix if orch_config is not None else '',
        )
        return (await _resolve(key)).to_response()

    async def _cancel_in_lane(request_id: str) -> dict[str, Any]:
        """merge_cancel for a live request this server holds no waiter for (task 5248).

        The merge lane cancels it by id, whoever awaits it; a cancel then
        retires it here exactly as the waiter path does.  A TaskWorkflow that
        awaits it blocks and escalates on the cancel; when none does, this
        server files that escalation itself, so no cancel goes unowned.
        """
        from orchestrator.merge_lane import (
            MergeCancelRefusal,
            MergeCancelVerdict,
            retire_cancelled_merge_request,
        )

        worker = _get_merge_worker(harness)
        verdict = (
            worker.cancel_request(request_id) if worker is not None
            else MergeCancelVerdict(request_id, MergeCancelRefusal.NOT_LIVE)
        )
        if verdict.refusal is not None:
            refusal_reasons = {
                MergeCancelRefusal.NOT_LIVE: (
                    f'Request {request_id!r} left the live merge queue before the '
                    'cancel reached it; poll merge_status for its outcome.'
                ),
                MergeCancelRefusal.FINALIZE_WINDOW: (
                    f'Request {request_id!r} is landing (its CAS is in progress); a '
                    'cancel now could abandon a merge that still lands. Poll '
                    'merge_status for its outcome.'
                ),
                MergeCancelRefusal.TRAIN_CANCEL_UNSUPPORTED: (
                    f'Request {request_id!r} is, or is being stacked into, a merge '
                    'train, and trains cannot be cancelled yet. Block the member '
                    "tasks instead, or wait for the train's outcome."
                ),
            }
            state = (
                _map_live_state(verdict.state) if verdict.state is not None
                else (await _resolve(_PollKey(request_id=request_id))).state
            )
            return {
                'cancelled': False,
                'state': state,
                'reason': refusal_reasons[verdict.refusal],
                'code': verdict.refusal.value,
            }
        workflow_awaits = verdict.awaited_by_workflow or (
            _registry is not None and verdict.branch is not None
            and _registry.has_workflow_waiter(verdict.branch, request_id)
        )
        await retire_cancelled_merge_request(
            request_id=request_id,
            branch=verdict.branch,
            task_id=verdict.task_id,
            registry=_registry,
            retention=_get_terminal_retention(harness),
            git_ops=getattr(harness, 'git_ops', None),
            event_store=event_store,
            reap_worktree=not verdict.lane_disposes_worktree,
        )
        if not workflow_awaits and verdict.task_id is not None:
            await _escalate_workflowless_cancel(verdict.task_id, request_id, verdict.branch)
        return {'cancelled': True, 'state': MergeState.abandoned, 'reason': None}

    async def _escalate_workflowless_cancel(
        task_id: str, request_id: str, branch: str | None,
    ) -> None:
        """File the L1 a TaskWorkflow would have filed for an operator's cancel."""
        await _submit_or_dedupe(Escalation(
            id=await asyncio.to_thread(queue.make_id, task_id),
            task_id=task_id,
            agent_role='escalation-server',
            severity='blocking',
            category='merge_cancelled_by_operator',
            summary=(
                f'Merge request {request_id} for task {task_id} cancelled by an '
                'operator (merge_cancel); no workflow awaited it and the branch '
                'was not merged. A later workflow for this task may resubmit; '
                'block the task to stop it'
            ),
            detail=(
                f'request_id={request_id} branch={branch} task_id={task_id}. The '
                'request was submitted with no TaskWorkflow awaiting it (journal '
                'recovery, the stranded-branch reaper, or an MCP merge_request '
                'whose submitter is gone).'
            ),
            level=1,
        ))

    # ── merge_cancel — explicit cancellation via waiter-future cancel (PRD β2 / task 1632) ──

    @mcp.tool()
    @_render_cancel_states
    async def merge_cancel(request_id: str) -> dict[str, Any]:
        """Cancel an in-flight merge request by its request_id.

        Accepts a single *request_id* parameter (authoritative merge-request identifier
        returned by merge_request).  Returns a dict with three fields, plus
        ``code`` when the merge lane refused a live request (path 1):

            cancelled (bool)  — True only when the request was cancelled by this call.
            state     (str)   — A ``shared.merge_state.MergeState`` member, except
                                that the live branch relays merge_status's live
                                state verbatim, including its deliberate
                                forward-compatible passthrough of an unmapped worker
                                state (escalation/src/escalation/server.py::_map_live_state).
                                {CANCEL_STATES}
                                Rendered at import from shared/src/shared/merge_state.py::CANCEL_STATES.
            reason    (str|None) — None on success; non-None string on every other path.
            code      (str)   — the lane's refusal, a MergeCancelRefusal value
                                ('not_live' | 'finalize_window' | 'train_cancel_unsupported').

        Branch order (every path returns; the one raise is a breached
        merge_status_answer.py invariant on path 1, which surfaces as a tool
        error naming it — a server defect, never a cancel outcome):
          1. Waiter absent from _waiters (finalized+popped, never submitted, server
             restarted, a coalesced id, or a request this server never held): resolve
             the request_id through merge_status's walk (live → current run → journal →
             prior runs → no_record; git needs a branch, so it is skipped).  A live hit
             (a workflow-enqueued, recovered, or otherwise waiterless request) is
             cancelled by the merge lane itself, MergeLane.cancel_request, then
             retired as on path 4; when no TaskWorkflow awaits it, this server files
             the merge_cancelled_by_operator L1 the workflow would have.  The lane
             refuses a request mid-CAS or a train: cancelled False with the lane's
             state and a ``code`` naming the refusal
             (orchestrator.merge_lane.MergeCancelRefusal).  A current-run
             outcome returns that state with 'Request already finalized; cannot
             cancel.'; an epistemic answer returns its state with the reason's hint.
             Coalesced submissions (in_flight / attached paths in merge_request) do
             not register a separate waiter — use the in-flight request_id
             (inflight_task_id / merge_status) to cancel.
          2. Waiter present, future already cancelled (idempotent double-cancel):
             {cancelled: False, state: 'abandoned', reason: ...}.
          3. Waiter present, future resolved-but-not-cancelled (mid-finalize window, i.e.
             worker delivered an outcome but the _waiters.pop done-callback hasn't run yet):
             {cancelled: False, state: <coarse terminal via map_terminal_state>, reason: ...}.
             Excepted futures (abnormal) map to state='blocked'.
          4. Waiter present, future pending: cancel the future, then FULLY RETIRE
             the entry (release the branch slot, reap the in-flight worktree via
             the C1 primitive, clear the sticky per-task result) BEFORE returning
             {cancelled: True, state: 'abandoned', reason: None}.

        RETIREMENT (task ε): on the pending path, after cancelling the future the
        entry is fully retired BEFORE returning via retire_cancelled_merge_request:
          - InFlightMergeRegistry: the branch slot is released synchronously-before-
            return (identity-guarded — only when it still belongs to this request_id,
            so a concurrent resubmit that reclaimed the slot is not clobbered).
          - the in-flight worktree is reaped via the C1 primitive
            remove_merge_worktree_guarded(reason='merge_cancel_retire').
          - the sticky per-task retention result is cleared (yield-then-forget: the
            cancel's _on_finalized records terminal 'abandoned' first, then forget
            removes it), so an immediate resubmit gets a FRESH entry and never
            coalesces onto / observes the cancelled corpse.
        Only the physical drop stays async: the merger drops the queued work item
        when it next dequeues it
        (orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker._request_abandoned),
        but orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker.snapshot
        stops listing a decided request at once.  Because retirement yields the
        loop (the C1 removal is awaited), the merge_request _waiters.pop
        done-callback fires during the first cancel, so an immediate double-cancel
        finds rec=None, misses the live tier and answers from the current-run tier.

        The tool is async so that future mutation runs on the event loop (not a FastMCP
        threadpool worker — PRD Open Q4 off-loop lesson).  The lookup → cancel sequence
        contains no await, preserving loop-synchronous race-freedom (I10) — on the
        waiter-present paths the only awaits are AFTER cancel, inside retirement.
        """
        rec = _waiters.get(request_id)

        if rec is None:
            answer = await _resolve(_PollKey(request_id=request_id))
            if answer.reason is not None:
                return {
                    'cancelled': False,
                    'state': answer.state,
                    'reason': (
                        f'No in-flight waiter for request_id {request_id!r}: '
                        + hint_for(answer.reason)
                    ),
                }
            if answer.source is MergeStatusSource.live:
                return await _cancel_in_lane(request_id)
            return {
                'cancelled': False,
                'state': answer.state,
                'reason': 'Request already finalized; cannot cancel.',
            }

        if rec.future.cancelled():
            # Idempotent double-cancel: future is already cancelled.
            return {
                'cancelled': False,
                'state': MergeState.abandoned,
                'reason': 'Request was already cancelled.',
            }

        if rec.future.done():
            # Mid-finalize window: the future resolved (not cancelled) but the
            # call_soon-scheduled _waiters.pop done-callback hasn't run yet.
            # Defensive: excepted futures are abnormal; treat as 'blocked'.
            if rec.future.exception() is not None:
                state: MergeState | str = MergeState.blocked
            else:
                state = map_terminal_state(rec.future.result().status)
            return {
                'cancelled': False,
                'state': state,
                'reason': 'Request already finalized; cannot cancel.',
            }

        # Pending waiter — cancel the future, then FULLY RETIRE the entry (task ε)
        # BEFORE returning: release the branch slot, reap the in-flight worktree
        # via the C1 primitive, and clear the sticky retention result, so an
        # immediate resubmit gets a FRESH entry.  lookup→cancel above stays
        # await-free (I10); the only awaits are here, after cancel.
        rec.future.cancel()
        from orchestrator.merge_lane import (
            retire_cancelled_merge_request,
        )
        await retire_cancelled_merge_request(
            request_id=request_id,
            branch=rec.branch,
            task_id=rec.task_id,
            registry=_registry,
            retention=_get_terminal_retention(harness),
            git_ops=getattr(harness, 'git_ops', None),
            event_store=event_store,
        )
        return {'cancelled': True, 'state': MergeState.abandoned, 'reason': None}

    # ── merge_relane — move an already-enqueued request between lanes (task 5246) ──

    @mcp.tool()
    async def merge_relane(
        lane: str,
        request_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Move a merge request that is still waiting for the merger into *lane*.

        A request's lane is decided ONCE, at enqueue, from ``merge_request``'s
        ``lane`` or the task's ``metadata.merge_lane``.  Editing that metadata
        afterwards moves nothing, so this tool is the lever for an
        already-enqueued request.  ``lane='high'`` gets the request picked
        ahead of every other lane, and ``lane='normal'`` demotes it.
        ``lane='docs'`` returns a request the queue classified docs-only to
        the docs lane; any other request is refused with ``'not_docs_only'``
        (``orchestrator/src/orchestrator/merge_lane/worker.py::
        SpeculativeMergeWorker.relane``).  It is non-preemptive: a merge or verify
        already in progress is never touched.

        Name the request with exactly one of *request_id* (as
        ``get_merge_queue`` lists it) or *task_id*.  A task coalesced into a
        train has no queue entry of its own, because coalescing retired its
        request id.  Address it by *task_id* instead: its whole train moves,
        named by ``via_train``.

        The LIVE lane changes at once.  The DURABLE lane is this tool's
        ``metadata.merge_lane`` write (``metadata_mode='merge'``, that key
        only) on every task the entry carries: the request's own task, or
        every member of a train.  A train's live lane is lost when the train
        dissolves (a restart drain dissolves an unstarted one), but its
        members re-enqueue at the written lane.  A relane into ``'docs'``
        writes ``'normal'``, since task metadata never names a queue-assigned
        lane (``escalation/src/escalation/merge_lane_resolution.py::
        durable_relane_lane``).  ``metadata_writes`` reports each write.  A ``written: False`` entry means that task will
        re-enqueue at its old lane, so set its ``metadata.merge_lane`` by
        hand.
        If you relane a request seconds after it was enqueued, re-read
        ``metadata_writes`` or ``get_task``: a workflow's whole-blob metadata
        write at the enqueue boundary can race the ``merge_lane`` write.

        Returns ``{relaned, lane, request_id, from_lane, via_train, task_ids,
        metadata_writes, refusal, state}``
        (orchestrator/src/orchestrator/merge_lane/types.py::RelaneOutcome).
        ``refusal`` is ``'already_picked'`` once the merger has taken the
        request (``state`` names where it is) and nothing is written.
        ``'not_docs_only'`` refuses a move into the docs lane.
        ``'not_found'`` can be transient while a request passes between two
        of the lane's containers, so re-read ``get_merge_queue`` before
        concluding it is gone.  Bad input or no merge worker returns
        ``{error, code, hint}`` with ``code`` ``'invalid_lane'``,
        ``'invalid_target'`` or ``'no_merge_worker'``, and nothing moves.

        Operator-only: this tool appears in no agent role's allow-list.
        """
        try:
            validated_lane = validate_relane_target(lane)
        except InvalidMergeLane as exc:
            valid = ', '.join(repr(v) for v in exc.valid_lanes)
            return {
                'error': f'invalid merge lane {exc.value!r}',
                'code': 'invalid_lane',
                'hint': f'lane must be one of: {valid}',
            }
        if (request_id is None) == (task_id is None):
            return {
                'error': 'name the request with exactly one of request_id or task_id',
                'code': 'invalid_target',
                'hint': 'a coalesced member is addressed by task_id',
            }
        worker = _get_merge_worker(harness)
        if worker is None or not hasattr(worker, 'relane'):
            return {
                'error': 'Merge worker not available',
                'code': 'no_merge_worker',
                'hint': 'the orchestrator is not running in this process',
            }
        outcome = worker.relane(validated_lane, request_id=request_id, task_id=task_id)
        if outcome.relaned:
            outcome = replace(
                outcome,
                metadata_writes=await _write_merge_lane_metadata(
                    outcome.task_ids, durable_relane_lane(outcome.lane),
                ),
            )
        answer = asdict(outcome)
        if outcome.refusal == 'not_found' and request_id is not None:
            answer['hint'] = (
                "a coalesced member's own request id is retired: address it by task_id"
            )
        return answer

    async def _write_merge_lane_metadata(
        task_ids: Sequence[str], lane: str,
    ) -> tuple[LaneMetadataWrite, ...]:
        """Persist *lane* as ``metadata.merge_lane`` on each task, concurrently.

        Through the scheduler's own ``update_task`` with ``metadata_mode='merge'``
        and only that key, so every sibling key is preserved.  Each result is
        reported, never swallowed: no scheduler counts as a failed write.
        """
        from orchestrator.merge_lane.types import (
            LaneMetadataWrite,
        )

        scheduler = getattr(harness, 'scheduler', None)

        async def _write(tid: str) -> LaneMetadataWrite:
            written = scheduler is not None and await scheduler.update_task(
                tid, {'merge_lane': lane}, metadata_mode='merge',
            )
            if not written:
                logger.warning('merge_relane: metadata.merge_lane=%s not written for task %s', lane, tid)
            return LaneMetadataWrite(task_id=tid, written=bool(written))

        return tuple(await asyncio.gather(*(_write(tid) for tid in task_ids)))

    return mcp
