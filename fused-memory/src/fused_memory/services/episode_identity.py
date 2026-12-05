"""The nine post-write identity passes over one Graphiti episode write, run under the caller's identity lock."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar

from shared.streak import KeyedStreaks

from fused_memory.backends.graphiti_client import ActiveEdgesError, AmbiguousEntityError
from fused_memory.middleware.dependency_direction_check import (
    DependencyDirectionFinding,
    build_dependency_index,
    check_dependency_direction,
    extract_dependency_facts,
)
from fused_memory.middleware.referent_repair_storm_escalator import (
    emit_referent_repair_storm_escalation,
)
from fused_memory.utils.canonical_labels import Referent, parse_node_name, scan_content
from fused_memory.utils.referent_resolution import (
    REFERENT_SOURCES,
    ReferentSet,
    local_referent,
)
from fused_memory.utils.referent_verification import (
    _REFERENT_FINDING_WARN_CAP,
    REFERENT_CHECKS,
    REFERENT_FINDING_AXES,
    ReferentFinding,
    ReferentStats,
    _candidate_pool,
    _candidate_targets,
    _endpoint_referent,
    _implausible_target_reason,
    _referent_sort_key,
    _unresolvable_reason,
)
from fused_memory.utils.task_naming import (
    group_task_node_families,
    task_node_referent,
)

if TYPE_CHECKING:
    from fused_memory.backends.graphiti_client import GraphitiBackend
    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
    from fused_memory.services.write_journal import WriteJournal

logger = logging.getLogger(__name__)

_T = TypeVar('_T')


# Canonical relational verb for dependency facts (mirrors routing/classifier.py:19).
# Used by _restore_superseded_dependency_edges to identify edges that should
# never be superseded by LLM edge-resolution.
_DEPENDENCY_FACT_RE = re.compile(r'\bdepends on\b', re.I)


def is_dependency_fact(fact: str | None) -> bool:
    """Return True when *fact* expresses a dependency relationship.

    Uses the canonical ``depends on`` phrasing (case-insensitive, word-boundary
    anchored) that matches the project's relational verb in classifier.py.
    """
    return bool(fact) and _DEPENDENCY_FACT_RE.search(fact) is not None  # type: ignore[arg-type]


# Priority-override facts carry several independent sub-attributes (e.g.
# boost_tier, pinned, reserve_now, TTL) that legitimately coexist as distinct
# valid edges on the same entity. Matching on the "priority override" phrase
# alone would treat all of those sub-attributes as one single-valued
# predicate and wrongly invalidate one when another is written — recreating
# the over-invalidation failure mode task 2111 fixed. Requiring BOTH tokens
# restricts this classifier to the genuinely single-valued TTL scalar named
# in the task 2265 incident, used by
# ``_invalidate_stale_superseded_ttl_edges`` to identify same-subject
# contradictions that Graphiti's upstream edge-resolver under-invalidated.
_PRIORITY_OVERRIDE_TTL_FACT_RE = re.compile(
    r'\bpriority[-\s]+override\b.*\bTTL\b|\bTTL\b.*\bpriority[-\s]+override\b',
    re.I | re.S,
)


def is_priority_override_ttl_fact(fact: str | None) -> bool:
    """Return True when *fact* expresses a priority-override TTL value.

    Requires BOTH a ``priority[-\\s]+override`` phrase AND a ``TTL`` token
    (case-insensitive, in either order) — see
    ``_PRIORITY_OVERRIDE_TTL_FACT_RE`` for why both are required. The
    separator allows one-or-more hyphen/whitespace characters (not just a
    single hyphen or ASCII space) so LLM-generated free text with double
    spaces, newlines, or other Unicode whitespace between the two words is
    still classified correctly.
    """
    return (
        bool(fact) and _PRIORITY_OVERRIDE_TTL_FACT_RE.search(fact) is not None  # type: ignore[arg-type]
    )


# Sibling of _PRIORITY_OVERRIDE_TTL_FACT_RE (task 2351, follow-up to 2319,
# esc-2319-8). reserve_now is the SAME class of single-valued scalar as TTL:
# the scheduler overrides table (server/tools.py) stores it as a single
# INTEGER column per task_id row, written/cleared via COALESCE the same way
# boost_tier/pinned/ttl_until are — never a list of co-existing values for one
# subject. So a fresh "reserve_now = true" (or false/cleared) fact leaving a
# pre-existing "reserve_now" edge with the opposite value still valid on the
# same subject is the identical under-invalidation risk task 2319 fixed for
# TTL — a reader (or the scheduler dispatch loop) could believe a reservation
# is active when it was cleared, or vice versa. Requiring BOTH the
# "priority override" phrase AND a reserve_now token (accepting the
# underscore/hyphen/space separator variants an LLM-generated fact might use,
# mirroring _PRIORITY_OVERRIDE_TTL_FACT_RE's own separator tolerance) keeps
# this matcher from collapsing other override sub-attributes (boost_tier,
# pinned, TTL) into the reserve_now predicate.
_PRIORITY_OVERRIDE_RESERVE_NOW_FACT_RE = re.compile(
    r'\bpriority[-\s]+override\b.*\breserve[-\s_]+now\b'
    r'|\breserve[-\s_]+now\b.*\bpriority[-\s]+override\b',
    re.I | re.S,
)


def is_priority_override_reserve_now_fact(fact: str | None) -> bool:
    """Return True when *fact* expresses a priority-override reserve_now value.

    Sibling of ``is_priority_override_ttl_fact`` (task 2351) for the
    reserve_now boolean scalar — same single-valued-per-subject shape and the
    same under-invalidation risk; see
    ``_PRIORITY_OVERRIDE_RESERVE_NOW_FACT_RE`` for why both tokens are
    required.
    """
    return (
        bool(fact)
        and _PRIORITY_OVERRIDE_RESERVE_NOW_FACT_RE.search(fact) is not None  # type: ignore[arg-type]
    )


def is_priority_override_scalar_fact(fact: str | None) -> bool:
    """Return True when *fact* matches any recognized single-valued
    priority-override scalar shape (TTL or reserve_now).

    Convenience combinator for callers that only need a single "is this fact
    SOME priority-override scalar shape" boolean, with no need to know which
    one. ``_invalidate_stale_superseded_ttl_edges`` (task 2319, extended by
    task 2351) does NOT call this function — it always needs to know WHICH
    class(es) a fact matches, to keep TTL and reserve_now from being
    collapsed into one predicate, so it calls
    ``priority_override_scalar_predicates`` directly for both the fire
    pre-filter and candidate matching. Using this union matcher for either of
    those would be unsafe: it cannot distinguish a fresh reserve_now write
    from a still-valid TTL edge on the same subject, which would
    re-invalidate the TTL edge (and vice versa) — see
    ``priority_override_scalar_predicates`` and the hook body.
    """
    return is_priority_override_ttl_fact(fact) or is_priority_override_reserve_now_fact(fact)


# The set of distinct single-valued priority-override predicate classes a fact
# can carry. TTL and reserve_now are DISTINCT, legitimately-coexisting
# sub-attributes on the same subject (see the module comment at the top of
# this section) — a fresh reserve_now write does NOT contradict a valid TTL
# edge, and vice versa. The stale-superseded hook uses this per-edge predicate
# set (never the union matcher) to decide which candidates a fresh edge
# actually supersedes: only same-predicate candidates are invalidated. Using
# the union matcher for candidate matching would collapse TTL and reserve_now
# into one class and re-introduce the cross-predicate over-invalidation the
# two-token matchers (task 2111 lineage) exist to prevent.
_PRIORITY_OVERRIDE_SCALAR_PREDICATES: tuple[tuple[str, Any], ...] = (
    ('ttl', is_priority_override_ttl_fact),
    ('reserve_now', is_priority_override_reserve_now_fact),
)


def priority_override_scalar_predicates(fact: str | None) -> frozenset[str]:
    """Return the set of single-valued priority-override predicate classes
    *fact* matches (a subset of ``{'ttl', 'reserve_now'}``).

    A fact normally matches exactly one class, but the return type is a set so
    a (rare) fact mentioning both scalars is handled without silently picking
    one. The stale-superseded hook invalidates a candidate edge only when its
    predicate set INTERSECTS the fresh edge's predicate set for the same
    subject — the discrimination that keeps a reserve_now write from
    invalidating a valid TTL edge (and vice versa).
    """
    if not fact:
        return frozenset()
    return frozenset(
        name for name, matcher in _PRIORITY_OVERRIDE_SCALAR_PREDICATES if matcher(fact)
    )


@dataclass
class ReconcileStats:
    """Aggregated counts from one ``_reconcile_episode_identity`` run.

    Returned to the caller and logged for observability — NOT wired into the
    durable write-journal schema (extending that schema is out of scope for task
    2202 / W6-β). Each int field mirrors the int return of the
    correspondingly-named post-write sweep — including
    ``stale_ttl_edges_invalidated`` (task 2319), the under-invalidation-
    direction counterpart of ``sibling_edges_restored``. ``errors`` collects
    the label of any sub-pass that raised (task 2202 step-4's best-effort
    guard); an all-zeros, empty-errors instance signals a fully-converged,
    idempotent reconcile.
    """

    edges_deduped: int = 0
    dependency_edges_restored: int = 0
    sibling_edges_restored: int = 0
    stale_ttl_edges_invalidated: int = 0
    nodes_resolved: int = 0
    task_names_normalized: int = 0
    #: The verification sub-pass's findings (task 3671, PRD leaf zeta). A
    #: STRUCTURED RECORD SET rather than an int, deliberately: zeta's
    #: postcondition is INV-2 structured-facts-at-failure — "which edge, which
    #: end, which check, what should it have pointed at" — and a count cannot
    #: carry any of that, which is exactly why the logger.debug-only int shape
    #: above is not enough for it. Leaf eta reads the findings off this field.
    referent_stats: ReferentStats = field(default_factory=lambda: ReferentStats())
    #: The repair sub-pass's records (task 3672, PRD leaf eta) — what was
    #: actually DONE about the findings on ``referent_stats``, including the
    #: two dispositions where the right answer was to do nothing. A structured
    #: record set for the same reason zeta's is: "we refused to guess at this
    #: edge end" is a fact an operator has to act on, and no count can carry
    #: it. Eta is the only WRITING consumer of zeta's detect-only output.
    repair_stats: ReferentRepairStats = field(
        default_factory=lambda: ReferentRepairStats()
    )
    #: The dependency-direction check's records (task 3770, the ninth
    #: sub-pass), one per finding it reported. A record whose
    #: ``contradicts_ground_truth`` is true names an edge that was retired.
    dependency_direction_findings: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def dependency_direction_flagged(self) -> int:
        """The number of dependency-direction findings reported this run."""
        return len(self.dependency_direction_findings)


#: THE closed vocabulary of repair dispositions (task 3672, PRD leaf eta).
#: The single normative site for the "what happened to this finding" field on
#: every repair record — an outcome must be REGISTERED here, never spelled as a
#: bare string at a call site, or the operator surface and leaf iota's rate key
#: off vocabularies that drift.
#:
#: The four are genuinely different answers to the operator's question, and the
#: split is load-bearing:
#:
#: * ``'repaired'``    — the ensure -> reassign sequence ran. ``moved=False``
#:   inside this outcome is ``reassign_edge``'s own corroborate-before-acting
#:   no-op (the edge was ALREADY correct), which is why the streak counts
#:   ``moved=True`` records rather than this outcome alone.
#: * ``'unrepairable'``— the edge was LEFT ALONE, and that was the right
#:   answer. THREE refusals share this outcome, because they share what the
#:   operator needs to know — nothing was written and nothing is broken:
#:   (i) zeta could not determine a correct target and eta REFUSED TO GUESS;
#:   (ii) zeta determined one from the whole-set fallback and eta found it
#:   IMPLAUSIBLE (:func:`_implausible_target_reason`); (iii) the target name
#:   resolves to a DUPLICATE-NAME group, which the repair path is not
#:   licensed to collapse (``AmbiguousEntityError``). ``reason`` is the field
#:   that distinguishes them, which is why the vocabulary is NOT widened to
#:   three members every consumer would then have to re-unify. All three are
#:   working as designed.
#: * ``'degenerate'``  — both ends of one edge would land on one node; the edge
#:   was skipped WHOLE. Also a refusal, which is why it shares
#:   ``flagged_unrepairable`` with the row above.
#: * ``'failed'``      — we tried and the backend did not cooperate. An
#:   INFRASTRUCTURE signal, deliberately not folded into the refusal bucket:
#:   conflating them would let a FalkorDB outage read as a scanner regression
#:   in leaf iota's rate, and would feed a false repair-storm streak. It also
#:   covers a repair DEFERRED because zeta's lookup of the target was degraded
#:   (:attr:`ReferentFinding.uuid_lookup_degraded`): nothing was written, since
#:   "could not look" is neither "absent" (mint) nor "present" (resolve), and
#:   the backend not answering is the same infrastructure signal.
class RepairOutcome(StrEnum):
    REPAIRED = 'repaired'
    UNREPAIRABLE = 'unrepairable'
    DEGENERATE = 'degenerate'
    FAILED = 'failed'


#: CONSECUTIVE episodes whose repair pass moved at least one edge endpoint
#: before the INV-4 storm alarm fires (task 3672, PRD leaf eta).
#:
#: TEN, which is this leaf's resolution of PRD OPEN QUESTION 1, taking the
#: PRD's own suggested value. Chosen against the measured base rate: ~0.22% of
#: live task-mentioning edges carry a conflated endpoint, arriving at random.
#: Ten consecutive episodes each needing a repair is not that distribution by
#: any reading, so the threshold trades a vanishing false-positive rate for a
#: detection delay of at most ten writes — the right side of that trade for an
#: alarm whose subject is a REGRESSION IN THE PRODUCER, which by definition
#: persists until someone fixes it.
#:
#: A LOWER value would page on ordinary clustering (a burst of writes about one
#: task family legitimately repairs several times running); a HIGHER one buys
#: nothing, because the condition does not self-heal.
REFERENT_REPAIR_STREAK_THRESHOLD: int = 10


@dataclass(frozen=True, kw_only=True)
class ReferentRepair:
    """What eta DID about one :class:`ReferentFinding` — the audit record.

    The eta half of INV-2 structured-facts-at-failure. zeta's finding says
    "this edge end is wrong and here is what it should point at"; this record
    says what was then done about it, including the two dispositions where the
    right answer was to do NOTHING. A dropped finding and a repaired one are
    indistinguishable to a downstream rate; an ``'unrepairable'`` record is the
    evidence a human uses to decide the case by hand.

    FROZEN, and its collection field is a TUPLE, for exactly the reason
    :class:`ReferentFinding` is: this is evidence for DESTRUCTIVE edge surgery,
    and ``frozen=True`` blocks attribute rebinding only — a list field would
    leave ``record.summaries_refreshed.append(...)`` open, letting a consumer
    quietly widen the claim about what this pass actually refreshed. The
    emptied-node stamp is applied with :func:`dataclasses.replace`, never
    mutation, for the same reason.

    Keyword-only because twelve fields, seven of them strings, is exactly the
    shape where a positional argument silently lands in the wrong slot.
    """

    #: The edge this record is about.
    edge_uuid: str
    #: Which end: ``'source'`` or ``'target'``. With :attr:`edge_uuid` this is
    #: the identity of the finding this record answers.
    which_end: str
    #: What happened. A bare string is coerced, and an unregistered one refused.
    outcome: RepairOutcome
    #: The node the edge end was attached to when the finding was recorded.
    old_endpoint_uuid: str
    #: Which zeta check produced the finding, carried through unchanged so a
    #: reader never has to join this record back to a ``ReferentStats`` to
    #: learn why the repair happened.
    check: str
    #: The node the end now points at. ``''`` when nothing was targeted (every
    #: outcome other than ``'repaired'``).
    new_endpoint_uuid: str = ''
    #: The canonical ``node_name`` of the referent that target denotes. ``''``
    #: when none — a finding zeta left unresolvable names no intended referent.
    intended_referent: str = ''
    #: Whether ``ensure_entity_node`` MINTED the target rather than resolving
    #: an existing node.
    minted: bool = False
    #: Whether ``reassign_edge`` actually moved the endpoint. ``False`` on its
    #: corroborated no-op arm — the edge was already correct.
    moved: bool = False
    #: Node uuids whose summary is known to reflect the post-repair edge set:
    #: the union of what ``reassign_edge`` reported refreshing itself and what
    #: eta's backstop then re-refreshed. Says what is true of the GRAPH, not
    #: what this method happened to call.
    summaries_refreshed: tuple[str, ...] = ()
    #: The uuid of an emptied node this pass deleted, when the narrow
    #: three-condition cleanup fired. ``''`` when nothing was deleted.
    deleted_emptied_node: str = ''
    #: Why, for the outcomes that did not repair — and on ``'unrepairable'``
    #: also WHICH of that outcome's three refusals fired
    #: (:class:`RepairOutcome`). Its AUTHOR therefore differs per
    #: arm, under one rule: whoever actually holds the fact says it.
    #:
    #: * NEVER-GUESS — carried VERBATIM from ``ReferentFinding.reason``. The
    #:   operator must see zeta's own explanation, not an eta paraphrase.
    #: * IMPLAUSIBLE TARGET — :func:`_implausible_target_reason`'s sentence.
    #:   zeta recorded this finding as RESOLVABLE, so its ``reason`` is empty
    #:   and there is nothing to carry: the refusal is eta's, so is the wording.
    #: * DUPLICATE-NAME REFUSAL — composed from ``AmbiguousEntityError``'s
    #:   STRUCTURED fields, a fact neither pass held until the write attempt.
    #:
    #: On the ``'failed'`` arm it carries the exception text, or, for a repair
    #: deferred on a degraded target lookup, eta's sentence saying so.
    reason: str = ''

    def __post_init__(self) -> None:
        try:
            outcome = RepairOutcome(self.outcome)
        except ValueError:
            raise ValueError(
                f'unregistered repair outcome {self.outcome!r}; registered outcomes are '
                f'{[member.value for member in RepairOutcome]}. Add it to RepairOutcome '
                'rather than recording a disposition no consumer can key off.'
            ) from None
        object.__setattr__(self, 'outcome', outcome)

    def to_dict(self) -> dict[str, Any]:
        """A plain, JSON-safe dict keyed exactly by this record's field names.

        The payload the operator warning and the storm escalation's detail
        carry. :attr:`summaries_refreshed` renders as a LIST because a tuple is
        not JSON, and the escalation detail is serialized.
        """
        return {
            'edge_uuid': self.edge_uuid,
            'which_end': self.which_end,
            'outcome': self.outcome.value,
            'old_endpoint_uuid': self.old_endpoint_uuid,
            'new_endpoint_uuid': self.new_endpoint_uuid,
            'intended_referent': self.intended_referent,
            'check': self.check,
            'minted': self.minted,
            'moved': self.moved,
            'summaries_refreshed': list(self.summaries_refreshed),
            'deleted_emptied_node': self.deleted_emptied_node,
            'reason': self.reason,
        }


@dataclass
class ReferentRepairStats:
    """What one ``_repair_episode_referents`` run did, and what it declined to do.

    The in-process half of eta's INV-2 record: returned on
    ``ReconcileStats.repair_stats`` and carried verbatim into the repair-storm
    escalation's detail, so the alarm ships the EVIDENCE rather than a count.

    Every summary count is a ``@property`` comprehension over :attr:`repairs`
    rather than a field, precisely so it CANNOT drift from the list it
    summarizes — the same property-not-field discipline
    :class:`ReferentStats` follows. A stored count is a second site that must
    be incremented in lockstep with every append.
    """

    repairs: list[ReferentRepair] = field(default_factory=list)

    @property
    def repaired(self) -> int:
        """Endpoints this pass actually MOVED.

        ``moved=True`` specifically, not merely ``outcome == 'repaired'``: a
        ``moved=False`` result is ``reassign_edge``'s corroborate-before-acting
        no-op, meaning the edge was already correct. Counting it would make the
        INV-4 storm streak fire on a graph that needed no repairs at all.
        """
        return sum(
            1 for r in self.repairs if r.outcome == RepairOutcome.REPAIRED and r.moved
        )

    @property
    def flagged_unrepairable(self) -> int:
        """Findings RECORDED AND LEFT ALONE — the NEVER GUESS disposition.

        Deliberately folds ``'unrepairable'`` and ``'degenerate'`` into ONE
        bucket: the task's NEVER GUESS rule assigns both the same disposition
        (recorded, not acted on), so the operator reads one number for "we
        refused to act". ``'failed'`` is excluded on purpose — see
        :class:`RepairOutcome`.
        """
        return sum(
            1 for r in self.repairs
            if r.outcome in (RepairOutcome.UNREPAIRABLE, RepairOutcome.DEGENERATE)
        )

    @property
    def degenerate_edges(self) -> int:
        """EDGES skipped whole, not records — a degenerate edge yields one
        record per end, and the operator's question is how many edges."""
        return len({r.edge_uuid for r in self.repairs if r.outcome == RepairOutcome.DEGENERATE})

    @property
    def failed(self) -> int:
        """Findings whose repair the backend thwarted; nothing was written.

        Both populations — attempted and raised, or deferred on a degraded
        target lookup — are defined by the ``'failed'`` bullet of
        :class:`RepairOutcome`.
        """
        return sum(1 for r in self.repairs if r.outcome == RepairOutcome.FAILED)

    @property
    def nodes_minted(self) -> int:
        """Repair targets ``ensure_entity_node`` had to create."""
        return sum(1 for r in self.repairs if r.minted)

    @property
    def nodes_deleted(self) -> int:
        """DISTINCT emptied nodes the cleanup phase deleted.

        Distinct, because two repairs moving endpoints off the same node stamp
        that one deletion onto both records.
        """
        return len({
            r.deleted_emptied_node for r in self.repairs if r.deleted_emptied_node
        })


class IdentityLockNotHeld(RuntimeError):
    """run() was called by a task that does not hold the group's identity lock."""

    def __init__(self, group_id: str) -> None:
        super().__init__(
            f'identity reconcile for group {group_id!r} refused: the calling task does not '
            f'hold its identity lock; call run() inside graphiti.identity_lock({group_id!r})'
        )
        self.group_id = group_id


@dataclass(frozen=True)
class EpisodeWriteResult:
    """What one graphiti_core ``add_episode`` result says about the write, read once.

    ``from_graphiti`` is the one defensive extraction of that result: the
    passes run after the episode is durable, so an unreadable shape must
    degrade to empty rather than raise.
    """

    episode_uuid: str | None
    edges: tuple[Any, ...]
    nodes: tuple[Any, ...]

    @classmethod
    def from_graphiti(cls, result: Any) -> EpisodeWriteResult:
        """Read *result*'s edges (``edges``, else ``entity_edges``), nodes and episode uuid.

        ``episode_uuid`` is ``None`` unless ``result.episode.uuid`` is a
        non-empty ``str``; a property that raises counts as absent.
        """
        if result is None:
            return cls(episode_uuid=None, edges=(), nodes=())
        edges = getattr(result, 'edges', None) or getattr(result, 'entity_edges', None) or ()
        nodes = getattr(result, 'nodes', None) or ()
        try:
            uuid = getattr(getattr(result, 'episode', None), 'uuid', None)
        except Exception:
            uuid = None
        return cls(
            episode_uuid=uuid if isinstance(uuid, str) and uuid else None,
            edges=tuple(edges),
            nodes=tuple(nodes),
        )


@dataclass(frozen=True)
class IdentityCounts:
    """A read-only snapshot of the reconciler's process-lifetime counters."""

    referent_sources: Mapping[str, int]
    findings: Mapping[str, int]
    repairs: Mapping[str, int]
    repair_streaks: Mapping[str, int]


class EpisodeIdentityReconciler:
    """Runs the identity passes over one episode write and owns their counters."""

    def __init__(
        self,
        *,
        graphiti: GraphitiBackend,
        write_journal: WriteJournal,
        known_projects: Mapping[str, str],
        taskmaster: TaskBackendProtocol | None,
        repair_streak_threshold: int = REFERENT_REPAIR_STREAK_THRESHOLD,
    ) -> None:
        self._graphiti = graphiti
        self._write_journal = write_journal
        self._known_projects: Mapping[str, str] = MappingProxyType(dict(known_projects))
        self._taskmaster = taskmaster
        self._repair_streak_threshold = repair_streak_threshold
        self._referent_source_counts: dict[str, int] = dict.fromkeys(REFERENT_SOURCES, 0)
        self._referent_finding_counts: dict[str, int] = dict.fromkeys(
            (*REFERENT_CHECKS, *REFERENT_FINDING_AXES), 0,
        )
        # Per group_id: the escalation queue is per-project, so one project's
        # clean writes must not reset another's run. Only the counts are read;
        # the storm gate thresholds them itself.
        self._referent_repair_streaks: KeyedStreaks[str] = KeyedStreaks(threshold=1)
        self._referent_repair_counts: dict[str, int] = dict.fromkeys(
            ('repaired', 'flagged_unrepairable', 'failed', 'nodes_minted', 'nodes_deleted'), 0,
        )
        self._dependency_direction_skip_logged = False

    @staticmethod
    def _normalize_fact(text: str) -> str:
        """Normalize a fact string for dedup comparison.

        Replicates graphiti_core's internal normalization:
        lowercase + collapse whitespace.  Two facts that differ only in
        capitalisation or spacing are treated as the same edge.
        """
        return re.sub(r'\s+', ' ', text.lower()).strip()

    async def _dedup_episode_edges(self, write: EpisodeWriteResult, *, group_id: str) -> int:
        """Remove duplicate edges produced by a single add_episode call.

        Graphiti's LLM extraction pipeline can emit multiple edges that
        express the same fact (same source_node_uuid, target_node_uuid,
        and normalised fact text).  This method groups the edges returned
        in *result* by that triple and deletes all but the first edge in
        each group via ``bulk_remove_edges``.

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with an ``edges`` attribute).
                    Handles ``None`` and objects with empty/missing edges
                    gracefully.

        Returns:
            Number of duplicate edges removed (0 when nothing to do).
        """
        edges = write.edges
        if not edges:
            return 0

        # Group edges by (source_node_uuid, target_node_uuid, normalized_fact)
        seen: dict[tuple[str, str, str], str] = {}   # key → first uuid
        duplicates: list[str] = []

        for edge in edges:
            src_uuid = getattr(edge, 'source_node_uuid', '') or ''
            tgt_uuid = getattr(edge, 'target_node_uuid', '') or ''
            fact_norm = self._normalize_fact(getattr(edge, 'fact', '') or '')
            edge_uuid = getattr(edge, 'uuid', '') or ''
            key = (src_uuid, tgt_uuid, fact_norm)

            if key in seen:
                duplicates.append(edge_uuid)
            else:
                seen[key] = edge_uuid

        if not duplicates:
            return 0

        logger.info('Deduplicating %d edge(s) after add_episode', len(duplicates))
        return await self._graphiti.bulk_remove_edges(duplicates, group_id=group_id)

    async def _dedup_episode_nodes(self, write: EpisodeWriteResult, *, group_id: str) -> int:
        """Resolve/collapse exact-name duplicate entity nodes touched by one add_episode call.

        graphiti_core's ingestion-time entity resolution (resolve_extracted_nodes)
        only resolves each extracted node against candidates surfaced by hybrid
        embedding+BM25 search — there is no guaranteed exact-name Cypher lookup.
        (Until FalkorDB index provisioning landed — docs/prds/falkordb-index-provisioning.md,
        task 3708, 2026-10-02 — no fulltext index existed, so the BM25 leg silently
        returned zero rows and this search was cosine-only.)
        When that search misses an existing canonical node, ingestion mints a
        brand-new node even though a node with the exact same name already
        exists. This sweep re-checks each entity name this episode touched by
        delegating to α's (task 2198) write-time-identity chokepoint
        ``GraphitiBackend._resolve_or_create_entity``, which resolves a lone
        match, no-ops on zero matches, and collapses >=2 matches into a
        canonical survivor via ``merge_entities``.

        Modelled on ``_dedup_episode_edges``; handles None / empty result the
        same way. Each resolve is best-effort (mirrors
        ``_restore_superseded_dependency_edges``): a transient backend error
        resolving one name must not fail an already-committed episode write,
        and must not stop subsequent names from being processed. Unresolved
        names simply survive to be healed the next time an episode touches
        that name.

        Runs under ``_execute_graphiti_write``'s ``identity_lock(group_id)``
        hold (via ``_reconcile_episode_identity``) and does no locking of its own.

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with a ``nodes`` attribute).
                    Handles ``None`` and objects with empty/missing nodes
                    gracefully.

        Returns:
            Number of distinct names that resolved to a non-None uuid (0
            when nothing to do). This is a resolve count, not a merge
            count — a name can resolve without any collapse having been
            necessary.
        """
        nodes = write.nodes
        if not nodes:
            return 0

        names: list[str] = []
        seen: set[str] = set()
        for node in nodes:
            name = getattr(node, 'name', '') or ''
            if not name or name in seen:
                continue
            seen.add(name)
            names.append(name)

        resolved = 0
        failed = 0
        for name in names:
            try:
                uuid = await self._graphiti._resolve_or_create_entity(name, group_id=group_id)
                if uuid is not None:
                    resolved += 1
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                # Best-effort: a transient backend error (lock contention,
                # write timeout) must not fail an already-committed episode
                # write.  Log and continue so the episode reports success.
                logger.exception(
                    'Failed to resolve exact-name entity %r after add_episode; '
                    'will retry on next episode',
                    name,
                )
                failed += 1

        if resolved > 0:
            logger.info('Resolved %d exact-name entity/entities after add_episode', resolved)
        if failed > 0:
            logger.warning(
                'Failed to resolve %d exact-name entity/entities after add_episode',
                failed,
            )
        return resolved

    async def _restore_superseded_dependency_edges(
        self, write: EpisodeWriteResult, *, group_id: str
    ) -> int:
        """Undo false dependency-edge invalidations caused by LLM edge-resolution.

        Graphiti's upstream ``add_episode`` LLM pipeline can falsely supersede
        existing "X depends on Y" edges when a new dependency fact is added for
        a hub entity (dependencies are additive, so supersession is wrong for
        them). This method scans the edges returned in *result* — exactly the
        edges this episode touched — and clears ``invalid_at`` for any that are
        both (a) invalidated AND (b) express a dependency fact.

        Modelled on ``_dedup_episode_edges``; handles None / empty result the
        same way. Legitimate dependency removals flow through
        ``remove_dependency`` (a different code path) and are unaffected.

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with an ``edges`` attribute).
                    Handles ``None`` and objects with empty/missing edges
                    gracefully.

        Returns:
            Number of dependency edges whose invalidation was reversed (0 when
            nothing to do).
        """
        edges = write.edges
        if not edges:
            return 0

        restored = 0
        failed = 0
        for edge in edges:
            if getattr(edge, 'invalid_at', None) is None:
                continue
            fact = getattr(edge, 'fact', '') or ''
            if not is_dependency_fact(fact):
                continue
            edge_uuid = getattr(edge, 'uuid', '') or ''
            try:
                await self._graphiti.update_edge(
                    edge_uuid, group_id=group_id, clear_invalid_at=True
                )
                restored += 1
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                # Best-effort: a transient backend error (lock contention,
                # write timeout) must not fail an already-committed episode
                # write.  Log and continue so the episode reports success.
                logger.exception(
                    'Failed to restore dependency edge %s; will retry on next episode',
                    edge_uuid,
                )
                failed += 1

        if restored > 0:
            logger.info(
                'Restored %d falsely-superseded dependency edge(s) after add_episode',
                restored,
            )
        if failed > 0:
            logger.warning(
                'Failed to restore %d dependency edge(s) after add_episode',
                failed,
            )
        return restored

    async def _restore_falsely_superseded_sibling_edges(
        self, write: EpisodeWriteResult, *, group_id: str
    ) -> int:
        """Undo false sibling-edge invalidations caused by LLM edge-resolution.

        Graphiti's upstream ``add_episode`` LLM pipeline can falsely supersede
        pre-existing edges that merely SHARE an entity node with a newly-added
        fact, even when the new fact does not contradict them (an
        over-triggering "most-recent-edge-wins per node" heuristic). A
        legitimate temporal supersession always replaces a fact between the
        SAME two entities with a newer fact between those same two entities,
        so graphiti both sets ``invalid_at`` on the old edge AND adds a new
        valid edge on that same node-pair. This method scans the edges
        returned in *result* — exactly the edges this episode touched — and
        clears ``invalid_at`` for any invalidated edge whose
        ``(source_node_uuid, target_node_uuid)`` pair is NOT restated by any
        surviving (``invalid_at is None``) edge in this same write: such an
        edge cannot be a legitimate supersession, so its invalidation is
        provably the sibling-invalidation bug.

        Known limitation: an invalidated edge whose node-pair IS restated by
        a surviving valid edge (a same-node-pair invalidation) is left
        untouched, since it may be a legitimate contradiction the LLM
        correctly resolved — that case is left to the LLM's judgment
        (documented follow-up, not handled here). The opposite-direction
        gap — a pre-existing edge the LLM failed to invalidate at all,
        left coexisting with a fresh contradictory edge — is handled for
        the narrow priority-override/TTL fact-shape by
        ``_invalidate_stale_superseded_ttl_edges`` (task 2319); it remains
        unhandled here for other fact shapes.

        Modelled on ``_restore_superseded_dependency_edges``; handles None /
        empty result the same way. Dependency-fact edges (``is_dependency_fact``)
        are excluded from restore candidates here even when their node-pair
        is unrestated: ``_restore_superseded_dependency_edges`` already
        restores every invalidated dependency edge unconditionally
        (regardless of node-pair) earlier in the same post-write chain, so
        this hook would otherwise issue a redundant second ``update_edge``
        call for the same edge. This keeps the two hooks' contracts
        non-overlapping without relying on any in-place mutation of *result*
        (the edge objects returned by ``add_episode`` are not refreshed by a
        subsequent ``update_edge`` call, so ``invalid_at`` here always
        reflects the pre-restore state regardless of hook order).

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with an ``edges`` attribute).
                    Handles ``None`` and objects with empty/missing edges
                    gracefully.

        Returns:
            Number of sibling edges whose false invalidation was reversed (0
            when nothing to do).
        """
        edges = write.edges
        if not edges:
            return 0

        restated_pairs: set[tuple[str, str]] = set()
        for edge in edges:
            if getattr(edge, 'invalid_at', None) is not None:
                continue
            src = getattr(edge, 'source_node_uuid', '') or ''
            tgt = getattr(edge, 'target_node_uuid', '') or ''
            restated_pairs.add((src, tgt))

        restored = 0
        failed = 0
        for edge in edges:
            if getattr(edge, 'invalid_at', None) is None:
                continue
            if is_dependency_fact(getattr(edge, 'fact', '') or ''):
                # Exclusively _restore_superseded_dependency_edges's domain —
                # it already restores every invalidated dependency edge
                # unconditionally, earlier in the same post-write chain.
                continue
            src = getattr(edge, 'source_node_uuid', '') or ''
            tgt = getattr(edge, 'target_node_uuid', '') or ''
            if (src, tgt) in restated_pairs:
                # Same-node-pair invalidation: possibly a legitimate
                # contradiction. Leave to the LLM's judgment.
                continue
            edge_uuid = getattr(edge, 'uuid', '') or ''
            try:
                await self._graphiti.update_edge(
                    edge_uuid, group_id=group_id, clear_invalid_at=True
                )
                restored += 1
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                # Best-effort: a transient backend error (lock contention,
                # write timeout) must not fail an already-committed episode
                # write.  Log and continue so the episode reports success.
                logger.exception(
                    'Failed to restore sibling edge %s; will retry on next episode',
                    edge_uuid,
                )
                failed += 1

        if restored > 0:
            logger.info(
                'Restored %d falsely-superseded sibling edge(s) after add_episode',
                restored,
            )
        if failed > 0:
            logger.warning(
                'Failed to restore %d sibling edge(s) after add_episode',
                failed,
            )
        return restored

    async def _invalidate_stale_superseded_ttl_edges(
        self, write: EpisodeWriteResult, *, group_id: str
    ) -> int:
        """Invalidate pre-existing stale priority-override scalar edges left
        behind when Graphiti's upstream LLM edge-resolver under-invalidates.

        Covers every predicate class recognized by
        ``priority_override_scalar_predicates`` — the TTL scalar (task 2319)
        and the reserve_now boolean scalar (task 2351, follow-up to 2319 via
        esc-2319-8) — since both are genuinely single-valued-per-subject
        fields on the scheduler override model and share the identical
        under-invalidation risk. The two classes are tracked and matched
        SEPARATELY throughout (see steps 1 and 3 below); this hook never
        collapses them via the ``is_priority_override_scalar_fact`` union
        matcher, which would re-invalidate a still-valid TTL edge on a fresh
        reserve_now write (or vice versa). The rest of this docstring refers
        to "priority-override/TTL" for historical continuity with task 2319,
        but every step applies equally to reserve_now facts.

        Mirror-image (under-invalidation direction) counterpart of
        ``_restore_falsely_superseded_sibling_edges`` (task 2111), which
        fixes the OVER-invalidation direction and documents this exact gap
        in its "Known limitation" note. Graphiti's ``dedupe_edges``/
        ``resolve_edge_contradictions`` pipeline can fail to set
        ``invalid_at`` on a pre-existing edge that a freshly-written edge
        contradicts, leaving two-or-more ``invalid_at is None`` edges
        asserting contradictory values for the same single-valued scalar
        (task 2265's TTL incident: 10800 and 86400 both valid for ~2h10m).

        Unlike the sibling hook, which scans only ``result``'s edges (because
        graphiti TOUCHES the edges it falsely invalidates, so they carry the
        fresh ``invalid_at`` and appear in the result), this hook must
        re-query live graph state: the pre-existing stale edge was NOT
        touched by this episode, so it is generally absent from
        ``result.edges``. It therefore:

        1. Scans *result* for the "authoritative fresh" set — valid
           (``invalid_at is None``) edges whose
           ``priority_override_scalar_predicates`` predicate-class set is
           non-empty — and records, per subject, which classes it wrote. If
           no edge yields a non-empty set, returns 0 without any graph query
           — this scopes the hook to fire only when the current episode
           actually wrote a priority-override/TTL or reserve_now fact.
        2. For each distinct SUBJECT (``source_node_uuid``) of an
           authoritative-fresh edge — never the object/target node — queries
           ``graphiti.get_valid_edges_for_node`` for every currently-valid
           edge on that node — including pre-existing stale edges this
           episode never touched. The target/object of a TTL fact is a
           generic value/concept node ("TTL", "X seconds") shared across
           every task that ever mentioned a TTL; because
           ``get_valid_edges_for_node`` is UNDIRECTED, querying that shared
           node would return — and this hook would then invalidate — the
           priority-override/TTL edges of OTHER subjects, silently destroying
           valid, current facts belonging to unrelated entities (the
           cross-entity over-invalidation failure mode this hook must NOT
           reintroduce). The subject Task node is on BOTH the stale and the
           fresh edge, so querying it alone still catches the genuine
           same-subject stale edge; the target query is both harmful and
           unnecessary. This is what enforces the docstring invariant that
           only *same-subject* single-valued scalars are superseded.
        3. Invalidates every returned edge that is not itself one of the
           authoritative-fresh edges AND whose own
           ``priority_override_scalar_predicates`` classes INTERSECT the
           fresh classes recorded for that same subject in step 1: it is a
           same-subject, SAME-PREDICATE contradiction of the fact just
           written. A candidate of a DIFFERENT scalar class — e.g. a
           still-valid TTL edge on a subject whose fresh write this episode
           was reserve_now — does not intersect and is left untouched, even
           though both are "priority-override scalar" facts; this
           intersection check is what keeps the two classes from being
           collapsed into one (see ``priority_override_scalar_predicates``).
           The invalidation timestamp is computed PER SUBJECT — the newest
           ``valid_at`` among *that subject's own* authoritative-fresh
           edges (falling back to ``datetime.now(UTC)`` only when that
           subject's fresh edge(s) carried no ``valid_at``), so the stale
           fact's supersession is stamped as of the moment that subject's
           own new fact became valid. A single episode may write fresh TTL
           facts for two different subjects at different ``valid_at``
           times; using a single global max across every subject instead
           would stamp an earlier subject's stale edge with a later
           subject's timestamp, reopening a same-subject overlap window
           between the two — the exact defect this hook exists to close.
           A processed-uuid set deduplicates edges reachable from more than
           one subject node (an undirected per-node query returns an edge
           spanning two queried subjects under both endpoints), so each
           stale edge is invalidated at most once. Each invalidation attempt is
           individually best-effort — mirroring the sibling hook's per-edge
           guard — so a transient backend failure for one stale edge is
           logged and counted but does not stop the remaining edges from
           being processed or fail the already-committed episode.

        This enforces the invariant that the newest write for a given
        (entity, predicate)-shape is the only ``invalid_at is None`` edge of
        that shape. It is idempotent: a re-run sees only the single
        surviving fresh edge and no-ops. It structurally cannot invalidate
        the fresh edge itself, since authoritative-fresh uuids are excluded
        from the invalidation candidates.

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with an ``edges`` attribute).
                    Handles ``None`` and objects with empty/missing edges
                    gracefully.
            group_id: The project graph to query/write.

        Returns:
            Number of stale priority-override/TTL edges invalidated (0 when
            nothing to do).
        """
        edges = write.edges
        if not edges:
            return 0

        keep_uuids: set[str] = set()
        subject_node_uuids: set[str] = set()
        # PER-SUBJECT predicate classes freshly written by THIS episode. A
        # candidate stale edge is invalidated only when its own predicate
        # class(es) intersect the fresh classes recorded for its subject —
        # NOT merely because it matches the union scalar matcher. TTL and
        # reserve_now legitimately coexist on one subject; a fresh reserve_now
        # write must not invalidate a still-valid TTL edge (and vice versa).
        subject_predicates: dict[str, set[str]] = {}
        # PER-SUBJECT supersession stamps, not a single global max: see the
        # docstring's step 3 for why using one global max across every
        # subject touched by this episode would be imprecise when the
        # episode writes fresh TTL facts for multiple distinct subjects at
        # different valid_at times.
        subject_stamps: dict[str, datetime] = {}
        for edge in edges:
            if getattr(edge, 'invalid_at', None) is not None:
                continue
            fresh_predicates = priority_override_scalar_predicates(
                getattr(edge, 'fact', '') or ''
            )
            if not fresh_predicates:
                continue
            edge_uuid = getattr(edge, 'uuid', '') or ''
            if edge_uuid:
                keep_uuids.add(edge_uuid)
            # SUBJECT-SCOPED: collect ONLY the subject/source node, never the
            # object/target. For a fact "Task N priority override TTL of X
            # seconds" the source is the subject Task node and the target is a
            # generic value/concept node ("TTL", "X seconds") shared across
            # every task that ever mentioned a TTL. get_valid_edges_for_node is
            # UNDIRECTED, so querying that shared target node would return the
            # priority-override/TTL edges of OTHER subjects and invalidate their
            # valid, current facts — the cross-entity over-invalidation failure
            # mode. The subject Task node is on BOTH the stale and the fresh
            # edge, so querying it alone still catches the genuine same-subject
            # stale edge; the target query is both harmful and unnecessary.
            src = getattr(edge, 'source_node_uuid', '') or ''
            valid_at = getattr(edge, 'valid_at', None)
            if src:
                subject_node_uuids.add(src)
                subject_predicates.setdefault(src, set()).update(fresh_predicates)
                if valid_at is not None and (
                    src not in subject_stamps or valid_at > subject_stamps[src]
                ):
                    subject_stamps[src] = valid_at

        if not keep_uuids:
            # This episode did not write a fresh priority-override/TTL fact —
            # nothing to supersede, and no graph query needed.
            return 0

        invalidated = 0
        failed = 0
        processed_uuids: set[str] = set()
        for node_uuid in subject_node_uuids:
            candidates = await self._graphiti.get_valid_edges_for_node(
                node_uuid, group_id=group_id,
            )
            # This subject's own stamp — the newest valid_at among its
            # authoritative-fresh edges, falling back to now(UTC) only when
            # unavailable for THIS subject (never another subject's stamp).
            stamp = subject_stamps.get(node_uuid) or datetime.now(UTC)
            # Predicate classes freshly written for THIS subject. Only a
            # candidate carrying one of these same classes is a genuine
            # supersession; a candidate of a different scalar class (e.g. a
            # valid TTL edge when the fresh fact was reserve_now) coexists
            # legitimately and must be left untouched.
            fresh_classes = subject_predicates.get(node_uuid, set())
            for candidate in candidates:
                candidate_uuid = candidate.get('uuid', '') or ''
                if not candidate_uuid or candidate_uuid in keep_uuids:
                    continue
                candidate_classes = priority_override_scalar_predicates(
                    candidate.get('fact', '') or ''
                )
                if not (candidate_classes & fresh_classes):
                    continue
                if candidate_uuid in processed_uuids:
                    # Undirected per-node query: an edge shared between two
                    # touched nodes is returned once per endpoint. Invalidate
                    # it at most once.
                    continue
                processed_uuids.add(candidate_uuid)
                try:
                    await self._graphiti.update_edge(
                        candidate_uuid, group_id=group_id, invalid_at=stamp,
                    )
                    invalidated += 1
                except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception:
                    # Best-effort: a transient backend error (lock contention,
                    # write timeout) must not fail an already-committed episode
                    # write.  Log and continue so the episode reports success.
                    logger.exception(
                        'Failed to invalidate stale priority-override/TTL edge %s; '
                        'will retry on next episode',
                        candidate_uuid,
                    )
                    failed += 1

        if invalidated > 0:
            logger.info(
                'Invalidated %d stale superseded priority-override/TTL edge(s) '
                'after add_episode',
                invalidated,
            )
        if failed > 0:
            logger.warning(
                'Failed to invalidate %d stale priority-override/TTL edge(s) after add_episode',
                failed,
            )
        return invalidated

    async def _check_dependency_direction(
        self, write: EpisodeWriteResult, *, group_id: str
    ) -> list[dict]:
        """Report extracted dependency facts whose direction Taskmaster rejects.

        The ninth post-write sub-pass (task 3770). The classification rules live
        in ``middleware/dependency_direction_check.py``.

        - Scope gate first: an episode with no dependency shorthand returns
          ``[]`` without reading Taskmaster.
        - The project root is ``self._known_projects[group_id]`` with no
          fallback. Task ids overlap across projects, so an unregistered group
          is refused with a WARNING rather than judged against another
          project's graph.
        - A finding that contradicts ground truth retires its edge with
          ``invalid_at`` only; the fact text is never rewritten. An UNSUPPORTED
          finding is reported and its edge stays valid.
        - Best-effort: a failed read or a failed retire never raises, and a
          missing Taskmaster is logged once and never raises.
          ``CancelledError``, ``KeyboardInterrupt`` and ``SystemExit``
          propagate.

        Returns:
            One record (``DependencyDirectionFinding.to_dict()``) per reported
            finding. A contradicting finding is reported only once its edge
            has actually been retired.
        """
        facts = extract_dependency_facts(write.edges)
        if not facts:
            return []
        if self._taskmaster is None:
            if not self._dependency_direction_skip_logged:
                self._dependency_direction_skip_logged = True
                logger.info(
                    'dependency_direction_check_skipped: reason=%s facts=%d',
                    'no task backend wired (config.taskmaster absent)', len(facts),
                )
            return []
        project_root = self._known_projects.get(group_id)
        if not project_root:
            logger.warning(
                'Dependency-direction check SKIPPED for group_id=%r: the group is '
                'absent from `_known_projects` (%d known project(s)), and no '
                'fallback root is used. %d dependency fact(s) go unchecked.',
                group_id, len(self._known_projects), len(facts),
            )
            return []

        try:
            edge_map = await self._taskmaster.get_dependency_edges(project_root)
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.exception(
                'Dependency-direction check could not read ground truth for %s; '
                'skipping this episode',
                project_root,
            )
            return []

        index = build_dependency_index(edge_map or {})
        records: list[dict] = []
        for finding in check_dependency_direction(facts, index):
            record = await self._report_dependency_direction_finding(
                finding, group_id=group_id,
            )
            if record is not None:
                records.append(record)
        return records

    async def _report_dependency_direction_finding(
        self, finding: DependencyDirectionFinding, *, group_id: str
    ) -> dict | None:
        """Log *finding*, retiring its edge if it contradicts ground truth.

        Returns its record, or ``None`` when the retire failed.
        """
        record = finding.to_dict()
        if not finding.contradicts_ground_truth:
            logger.warning(
                'Extracted dependency fact is unsupported by Taskmaster ground '
                'truth (%s), edge %s left valid: %r — %s',
                finding.classification, finding.edge_uuid, finding.fact,
                record['ground_truth'],
            )
            return record
        logger.warning(
            'Extracted dependency fact contradicts Taskmaster ground truth (%s), '
            'retiring edge %s: %r — %s',
            finding.classification, finding.edge_uuid, finding.fact,
            record['ground_truth'],
        )
        try:
            await self._graphiti.update_edge(
                finding.edge_uuid, group_id=group_id, invalid_at=datetime.now(UTC),
            )
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.exception(
                'Failed to retire direction-mismatched edge %s; '
                'will retry on the next episode that re-asserts it',
                finding.edge_uuid,
            )
            return None
        return record

    async def _normalize_task_node_names(self, write: EpisodeWriteResult, *, group_id: str) -> int:
        """Collapse every spelling of a touched task's node onto 'Task N'.

        graphiti_core's LLM entity extraction mints task-entity nodes under
        whichever spelling the source text used — 'task 132', 'tasks 153',
        'task #1153' — so one task accumulates a FAMILY of same-meaning nodes
        that split its edges. This pass repairs the families the episode just
        touched (task 2110; rewritten family-keyed by task 5264).

        It is keyed on the FAMILY, not on the arriving spelling. Keying on the
        arrival had two structural blind spots, and the first is the one that
        mattered most:

        1. When extraction happened to mint the ALREADY-CANONICAL spelling,
           the pass returned before issuing a single backend call. An episode
           about a fragmented task was therefore structurally unable to heal
           it — the more canonical the extraction, the less repair happened.
        2. Even on a bad-name arrival only TWO exact names were ever probed,
           the arriving one and the canonical one. A third spelling in the
           same family was never looked at, so a 3-way split collapsed to 2 at
           best and re-split on the next differently-spelled extraction.

        Both are fixed by one group-scoped probe per distinct task NUMBER, via
        ``find_entity_nodes_by_name_substring``. That probe is a deliberately
        dumb prefilter — a ``CONTAINS`` match that also returns 'Task 6051',
        'Task 1605' and the foreign 'reify:605' — and precision comes
        afterwards from ``group_task_node_families``, which applies
        ``task_naming``'s one acceptance rule. Keeping the rule in Python is
        what stops a second copy of the task-label vocabulary appearing inside
        a Cypher string, where it could be neither tested nor kept in step with
        utils/canonical_labels.py.

        Survivor selection is ONE rule: the family's first member under the
        backend's survivor-first ordering (highest provenance_rank, then oldest,
        then uuid — where provenance_rank is valid RELATES_TO plus Episodic
        MENTIONS, task 4986, so episode links now count toward survival too)
        survives, every other member is merged into it, and it is renamed onto
        the canonical name last. The earlier two-branch policy — a
        canonically-named node wins regardless of provenance — existed to avoid
        recreating the exact-name duplicate ``_dedup_episode_nodes`` resolves.
        Where the two policies differ is the tracked motivating case: with
        'Task 605' holding 2 edges and 'task 605' holding 13, the old rule
        dragged 13 edges across and the new one moves 2.

        What keeps that exact-name duplicate from reappearing is the ORDER,
        not family-keying on its own. Renaming first would leave the
        just-renamed survivor and the family's pre-existing canonical member
        BOTH named 'Task N' between the two awaits, and this pass is
        best-effort — so a merge failing there would leave that pair behind.
        ``_dedup_episode_nodes`` has already run by then, earlier in
        ``_reconcile_episode_identity``, and nothing later in the chain
        collapses it, so the pair would survive until some future episode
        mentions that task again — which for the fragmented families this
        repair exists for is exactly what may never happen.
        Merging first cannot mint a same-name twin, and a failed
        rename merely leaves one fully-collapsed node under a non-canonical
        name, which the next episode touching that task renames.

        Each family is best-effort (mirrors ``_dedup_episode_nodes``): this
        runs after the episode is already committed, so a transient backend
        error for one family must neither fail that write nor stop the
        remaining families. An unrepaired family simply survives to be healed
        the next time an episode touches that task.

        Args:
            result: The value returned by ``add_episode`` (typically an
                    AddEpisodeResults object with a ``nodes`` attribute).
                    Handles ``None`` and objects with empty/missing nodes
                    gracefully.
            group_id: Project graph the episode was written to.

        Returns:
            Number of nodes successfully renamed or merged into a canonical
            survivor (0 when nothing to do).
        """
        nodes = write.nodes
        if not nodes:
            return 0

        # De-duplicated on the Referent rather than on the raw spelling, so an
        # episode carrying both 'Task 605' and 'task 605' probes once: probe
        # count tracks tasks touched, not spellings extraction produced.
        referents: dict[Referent, None] = {}
        for node in nodes:
            referent = task_node_referent(getattr(node, 'name', '') or '')
            if referent is not None:
                referents[referent] = None

        fixed = 0
        failed = 0
        for referent in referents:
            try:
                candidates = await self._graphiti.find_entity_nodes_by_name_substring(
                    referent.number, group_id=group_id,
                )
                members = group_task_node_families(candidates).get(referent, [])
                if not members:
                    continue
                survivor = members[0]
                for member in members[1:]:
                    await self._graphiti.merge_entities(
                        member['uuid'], survivor['uuid'], group_id=group_id,
                    )
                    fixed += 1
                if survivor['name'] != referent.node_name:
                    await self._graphiti.rename_entity_node(
                        survivor['uuid'], referent.node_name, group_id=group_id,
                    )
                    fixed += 1
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                # Best-effort: a transient backend error (lock contention,
                # write timeout) must not fail an already-committed episode
                # write. Log and continue so the episode reports success.
                logger.exception(
                    'Failed to normalize task node family %r after add_episode; '
                    'will retry on next episode',
                    referent.node_name,
                )
                failed += 1

        if fixed > 0:
            logger.info(
                'Normalized %d task-entity node name(s) after add_episode', fixed,
            )
        if failed > 0:
            logger.warning(
                'Failed to normalize %d task-entity node family/families after add_episode',
                failed,
            )
        return fixed

    async def _verify_episode_referents(
        self, write: EpisodeWriteResult, *, group_id: str, referents: ReferentSet,
        content: str = '', referent_source: str = 'derived',
        ambiguous: ReferentSet | None = None,
    ) -> ReferentStats:
        """Verify each edge hangs off a node this write is actually ABOUT.

        The write-time verification sub-pass (task 3671, PRD leaf zeta). Leaf
        gamma resolves WHICH referents a write is about and leaf epsilon threads
        that set through the durable queue to ``_execute_graphiti_write``; this
        pass closes the loop by walking the committed episode's edges and asking,
        per endpoint, whether the node the edge landed on is one of them.

        DETECTS AND RECORDS ONLY — it performs no writes of any kind. The repair
        (``ensure_entity_node`` -> ``reassign_edge`` -> ``refresh_entity_summary``)
        and the repair-storm streak escalation are leaf ETA's; this pass's output
        is the structured evidence eta acts on. A finding whose correct target
        cannot be determined is RECORDED and LEFT ALONE, never guessed at.

        RUNS LAST in ``_reconcile_episode_identity``, and that ordering is
        load-bearing in one direction: any repair eta performs, and the
        ``new_endpoint_uuid`` this pass resolves, must describe POST-normalization
        topology. Minting a 'Task N' node before ``_normalize_task_node_names``
        ran would create exactly the duplicate that pass exists to collapse.

        The DETECTION verdict, by contrast, is deliberately invariant across that
        normalization, because endpoint names are keyed through
        :func:`~fused_memory.utils.canonical_labels.parse_node_name` rather than
        compared as raw strings: ``parse_node_name('task #3127')`` and
        ``parse_node_name('Task 3127')`` yield the IDENTICAL frozen
        :class:`Referent`. That is what makes the in-memory ``result.nodes`` names
        sufficient even though a rename or merge may have just moved out from
        under them — and it is why this pass costs zero extra backend round-trips
        on the clean path, rather than one ``get_node_text`` per endpoint
        serialized inside the per-group identity lock.

        Runs INSIDE ``identity_lock`` (see ``_execute_graphiti_write``), so
        no wrongly-attached state is ever externally visible between the write
        and its verification.

        THE C' POST-LLM VETO FOLDS IN HERE; it is not a second mechanism, and its
        absence is not an oversight. Post-write, "extracted Task N was merged onto
        the Task M node" is observationally IDENTICAL to "an edge about Task M is
        attached to a Task N node" — which the checks below already detect. A
        separate veto would be two sites that must agree byte-for-byte, the INV-5
        lockstep duplication utils/canonical_labels.py exists to prevent. The PRD
        says so outright: it is "not a distinct leaf".

        SET MEMBERSHIP: an endpoint whose parsed referent is not in *referents* is
        a node this write never declared itself to be about. This catches the
        dominant measured live shape, whose defining signature is that the
        landed-on number is never named by the fact at all.

        This arm carries ONE GUARD of its own: an endpoint whose project
        qualifier names no project the constructor's ``known_projects=`` registered is skipped
        rather than checked, and counted in
        :attr:`ReferentStats.endpoints_unregistered_qualifier` so the skip is
        legible as a skip and never as an agreement. The guard is fail-closed on
        an empty registry and does not apply to the pairing arm; the reasoning
        is at the guard itself.

        PER-EDGE PAIRING: if the edge's own FACT cites at least one task
        referent and the endpoint's referent is not among them, the fact talks
        about ``Task M`` while the edge landed on ``Task N``. This is what
        catches mode (iii), where BOTH numbers are legitimately declared and
        membership therefore cannot fire — the live case being an episode that
        minted 'Task 3074' and 'Task 3075' 60us apart. Resolved decision 7:
        neither check alone is sufficient, so both run.

        The two are ORDERED, not additive. Membership is evaluated first and
        wins the label, so an endpoint failing both is reported exactly ONCE.

        RESOLVABILITY is decided by :func:`_candidate_targets`, whose rule
        reproduces every row of the PRD's boundary-test sketch. Exactly one
        surviving candidate means the correct target is determined; zero or more
        than one means it is not, and the finding is recorded with
        ``resolvable=False`` and a reason rather than dropped or guessed at.

        AMBIGUITY IS A SEPARATE INPUT, NOT SOMETHING THE DECODED SET IMPLIES.
        Gamma routes a number claimed by BOTH a bare own-project mention and a
        foreign-qualified reference in the same content to
        ``LabelScan.ambiguous`` and EXCLUDES it from ``.referents`` — "recorded,
        not guessed". A consumer reading the decoded set alone therefore cannot
        tell an AMBIGUOUS endpoint from a genuine conflation: both are simply
        non-members. An endpoint in the ambiguity set is still DETECTED and
        RECORDED (it really is outside the declared set), but never made
        ``resolvable``: the PRD's boundary row is "treated as undeclared;
        recorded, not guessed". The veto itself lives in
        :func:`_candidate_pool` beside its two siblings, so all three read at
        ONE site (INV-5).

        THE SET IS READ OFF THE WIRE, NOT RE-DERIVED (task 5262).
        ``DecodedReferents.to_wire`` carries ``.ambiguous`` as a third key, so the
        *ambiguous* argument IS the producer's own answer and this pass simply
        believes it. That removes a SECOND SCAN SITE — the lockstep duplication
        gamma's own comment flags canonical_labels as existing to prevent — and
        it removes a real drift window, not a theoretical one: the producer
        scans at ENQUEUE and now narrows with the project registry, this pass
        runs at DEQUEUE across a durable queue, and a restart that changed the
        registry between them would leave a re-derivation disagreeing with the
        producer about which endpoints were contested.

        ``None`` — the row carried no such key, so it was enqueued before task
        5262 — is the ONLY case that re-derives, and it re-derives PERMISSIVELY
        (no ``known_project_ids``), because that is what reproduces the
        pre-change producer exactly. ``()`` is NOT ``None``: it means the
        producer found nothing ambiguous, which is believed rather than
        re-checked. The fallback scan is ONE per episode, after the edgeless
        early-out, so even a legacy row pays for it only when there is
        something to check.

        An EMPTY *referents* makes the whole pass a no-op, honouring the contract
        ``resolve_referents`` publishes in its own docstring ("an EMPTY
        ``.referents`` carries nothing to test membership against, so a downstream
        verifier must no-op on it regardless of ``.source``") and the PRD's
        ``source='none'`` boundary row ("no repair attempted").

        Args:
            result: The value returned by ``add_episode`` (typically an
                AddEpisodeResults object). ``None``, edgeless, and
                missing-attribute results are all handled the same way the
                sibling post-write sweeps handle them.
            group_id: The project graph this episode was written to.
            referents: The referent set leaf epsilon decoded off the queue
                payload — what this write DECLARED itself to be about.
            content: The episode body, threaded from ``payload['content']``.
                Read ONLY on the ``ambiguous is None`` legacy path, to re-derive
                the pre-change producer's ambiguity set; a row that carries the
                wire key never scans it. Defaults to ``''`` — no content, no
                ambiguity — which is the pre-threading behaviour exactly.
            referent_source: The ``ReferentSource`` leaf epsilon decoded
                alongside *referents*, one of :data:`REFERENT_SOURCES`. Read only
                by :func:`_candidate_pool`, to decide whether the
                whole-declared-set fallback is licensed. Defaults to
                ``'derived'``, the source on which that rule is unchanged.
            ambiguous: The PRODUCER's ambiguity set, read off the wire. ``()``
                means the producer found nothing ambiguous and is BELIEVED;
                ``None`` means the row carried no such key and is answered with
                the permissive re-derivation from *content*. Defaults to
                ``None``, so a caller predating task 5262 keeps re-deriving.
                See the AMBIGUITY paragraphs above for why the two are not
                interchangeable.

        Returns:
            A :class:`ReferentStats` recording what was walked and every finding.
            All-zero with no findings means "every checkable endpoint agreed".
        """
        stats = ReferentStats()
        if not referents:
            return stats
        edges = write.edges
        if not edges:
            return stats

        # THE PRODUCER'S AMBIGUITY SET, PREFERRED OFF THE WIRE (task 5262).
        # `.ambiguous` is `DecodedReferents.to_wire`'s third key, so the set that
        # decided what γ excluded from `.referents` arrives here verbatim
        # instead of being reconstructed. That removes the SECOND SCAN SITE
        # γ's own comment flags as the INV-5 lockstep duplication
        # canonical_labels exists to prevent.
        #
        # IT IS ALSO THE RESOLUTION OF THE QUEUE-CROSSING DRIFT. The producer
        # scans at ENQUEUE, this pass runs at DEQUEUE on the far side of a
        # durable SQLite queue, and the producer now narrows its scan with the
        # project registry. A restart that changes `DASHBOARD_KNOWN_PROJECT_ROOTS`
        # between the two would silently desynchronize any re-derivation —
        # VETO 1 would then fail to fire where the producer said it should, and
        # an AMBIGUOUS endpoint would reach eta as a destructive repair
        # instruction. Threading the RESULT makes the two sets incapable of
        # disagreeing at all, which is strictly stronger than narrowing both in
        # lockstep.
        #
        # `None` IS NOT `()`, and collapsing them into a truthiness test
        # reopens exactly that drift. `None` means the row carried no
        # 'ambiguous' key — i.e. it was enqueued by pre-task-5262 code, whose
        # producer scanned PERMISSIVELY — so only a PERMISSIVE re-derivation
        # (no `known_project_ids`) reproduces that producer byte-for-byte. `()`
        # means the producer told us nothing was ambiguous, which must be
        # BELIEVED: re-deriving there would scan with whatever registry happens
        # to be live now and could manufacture an ambiguity the producer never
        # saw.
        #
        # BOTH ARMS GO THROUGH `local_referent`, for the same reason the
        # endpoint parse below does: `scan_content` preserves the qualifier it
        # read, so a self-qualified ambiguous mention ('dark_factory:2500')
        # would otherwise compare unequal to the locally-classified endpoint
        # referent and the veto would silently miss. The wire carries that
        # spelling verbatim, so the normalization is needed on the wire arm too
        # and not merely inherited from the old one.
        if ambiguous is not None:
            ambiguous_referents = frozenset(
                local_referent(ref, group_id=group_id) for ref in ambiguous
            )
        else:
            ambiguous_referents = frozenset(
                local_referent(ref, group_id=group_id)
                for ref in scan_content(content, group_id=group_id).ambiguous
            ) if content else frozenset()

        # The episode's own node names, which is all the detection needs — see
        # the parse_node_name invariance note above. Same defensive
        # `getattr(..., '') or ''` idiom the sibling sweeps use, since a mocked
        # or partially-populated result must degrade rather than raise inside an
        # already-committed write's critical section.
        names_by_uuid: dict[str, str] = {}
        for node in write.nodes:
            node_uuid = getattr(node, 'uuid', '') or ''
            node_name = getattr(node, 'name', '') or ''
            if node_uuid and node_name:
                names_by_uuid[node_uuid] = node_name

        # Membership is tested on Referent OBJECTS (frozen => hashable, equality
        # on the (kind, project_id, number) triple), never on rendered names.
        # `referent_names` is the human-readable rendering carried on the record.
        referent_set = frozenset(referents)
        referent_names = tuple(r.node_name for r in referents)

        for edge in edges:
            stats.edges_scanned += 1
            edge_uuid = getattr(edge, 'uuid', '') or ''
            # BOTH ends are resolved before EITHER is checked: the candidate
            # rule needs the OTHER end's referent (a target equal to it would be
            # the self-loop `reassign_edge` refuses), which is only knowable once
            # both names are parsed.
            ends: list[tuple[str, str, str, Referent | None]] = []
            for which_end, attr in (
                ('source', 'source_node_uuid'), ('target', 'target_node_uuid'),
            ):
                endpoint_uuid = getattr(edge, attr, '') or ''
                endpoint_name = names_by_uuid.get(endpoint_uuid, '')
                if not endpoint_name:
                    # This episode's result does not name the node this edge end
                    # points at, so its name is unknown and it cannot be checked.
                    # COUNTED rather than skipped silently: a check that did not
                    # run is not a check that passed.
                    stats.endpoints_unresolved += 1
                # THROUGH `local_referent`, never a bare `parse_node_name`.
                # The parser preserves the qualifier it read, so in group
                # 'dark_factory' an endpoint node named 'dark_factory:3127'
                # parses FOREIGN while `scan_content` and `resolve_referents`
                # both answer the LOCAL 'Task 3127' for that same spelling.
                # Comparing the two directly made a self-qualified endpoint
                # unequal to the very referent the write DECLARED itself to be
                # about: set-membership fired, and the corroboration veto could
                # not save it either, because `endpoint in cited` compares a
                # foreign-qualified endpoint against a locally-classified
                # citation. The self-qualified reclassification is
                # SOURCE-INVARIANT by contract (referent_resolution's module
                # docstring) and this is its fourth consumer.
                ends.append((
                    which_end,
                    endpoint_uuid,
                    endpoint_name,
                    _endpoint_referent(endpoint_name, group_id=group_id),
                ))

            if all(end[3] is None for end in ends):
                # Neither end is a canonical task label, so neither citation
                # rule below is reachable and the scan would produce a value
                # nothing reads. This is the ~99% shape, and skipping it here is
                # the whole point of computing the scan AFTER the ends rather
                # than before them: the pass runs SERIALIZED inside the
                # per-group `identity_lock` critical section that every
                # other same-group write queues behind, so a regex pass per edge
                # is charged to that queue. `endpoints_unresolved` has already
                # been counted above; the loop below would `continue` on every
                # end anyway, so this is an efficiency short-circuit and not a
                # coverage one.
                continue

            # Scanned AT MOST ONCE PER EDGE, and only once an endpoint is a task
            # label — never once per endpoint. The FACT is what pairing reads —
            # not the episode content — because the fact is the per-edge
            # assertion whose subject must match the endpoint it landed on; the
            # episode body is about the write as a whole and cannot discriminate
            # between two edges of the same episode.
            #
            # Computed HERE, after both ends are parsed and before either is
            # checked, so the single scan still serves both endpoints: hoisting
            # it into the endpoint loop below would scan a two-task-endpoint
            # edge twice, which is the property the original eager placement
            # bought and this deferral must not give back.
            #
            # PERMISSIVE mode (no `known_project_ids`) ON PURPOSE, and now a
            # DELIBERATE ASYMMETRY rather than a shared default: the three
            # producer call sites DO narrow with `self._known_projects`
            # (task 5262). Threading it here too would DROP a foreign reference
            # the fact genuinely makes — turning a true negative into a false
            # pairing finding. Narrowing is right for the producer, which is
            # deciding what a write is ABOUT and must not mint a referent out
            # of 'localhost:6379'; it is wrong here, where the question is
            # whether this edge's fact NAMES the node the edge landed on, and a
            # citation is evidence whether or not the factory knows that
            # project.
            #
            # `scan.refs` already excludes `scan.ambiguous`, so nothing further
            # is filtered out here: an ambiguous reference is deliberately
            # invisible to this check rather than evidence for it.
            cited = frozenset(
                scan_content(
                    getattr(edge, 'fact', '') or '', group_id=group_id,
                ).refs
            )
            # The referents this edge's fact names that the write also DECLARED
            # itself to be about — i.e. the concrete alternatives this edge
            # could actually belong on. Computed once per edge, beside `cited`,
            # because both endpoints test against it.
            cited_declared = cited & referent_set
            # The same citations rendered for the RECORD, so a finding carries
            # the evidence that decided it and not merely the declared set it
            # was compared against. Sorted through `_referent_sort_key`, the
            # single site for that rule, and for the reason it documents:
            # `cited` is a frozenset, whose iteration order is not stable across
            # processes under hash randomization.
            #
            # LAZY and memoized per EDGE, for the same reason the scan above is
            # deferred and in the same critical section. Its only reader is the
            # `ReferentFinding(...)` site below — the ~0.2% path — so paying a
            # sort plus a rendering on every task-labelled edge that produces no
            # finding is the identical waste deferring the scan just removed,
            # charged to the same serialized per-group `identity_lock`
            # queue. `None` is the sentinel rather than a falsy default because
            # `()` is a LEGITIMATE computed value (a fact citing nothing), and
            # per-edge rather than per-endpoint so both ends of one edge still
            # share ONE rendering.
            cited_names: tuple[str, ...] | None = None

            for index, end in enumerate(ends):
                which_end, endpoint_uuid, endpoint_name, endpoint_referent = end
                if endpoint_referent is None:
                    # Unresolvable (counted above), not a task label at all
                    # ('MergeWorker'), or a name that merely MENTIONS one
                    # ('Task 42 orchestrator' — parse_node_name is anchored).
                    continue
                stats.endpoints_checked += 1
                # `1 - index` is the other end of a two-element list.
                other_referent = ends[1 - index][3]
                # ORDERED, NOT ADDITIVE. Membership is evaluated FIRST and
                # wins the label, so an endpoint failing BOTH checks reports the
                # stronger, more specific signal exactly once. Two findings
                # naming the same (edge_uuid, which_end) would hand eta two
                # repair instructions for one edge end that it would have to
                # reconcile before acting, and would double-count in iota's
                # rate. "Both checks run" is a coverage claim, not a licence to
                # emit two findings for one wrong endpoint.
                #
                # `if cited_declared` on the pairing arm is LOAD-BEARING, not a
                # micro-optimization: a fact citing no task number is
                # UNINFORMATIVE about which node its edge belongs on, never
                # contradictory (resolved decision 8; gamma's
                # `_conflicting_referents` choice 4, one level down). A scanner
                # blind spot — bare digits, a reference by title, a hard-wrapped
                # qualified ref — must never manufacture evidence for
                # destructive edge surgery.
                #
                # The guard is the DECLARATION-CORROBORATED citation, not merely
                # a non-empty one, because per-edge pairing is a discriminator
                # AMONG DECLARED REFERENTS (resolved decision 7; the PRD's mode
                # (iii) row repairs to `Task 3075`, itself declared) — not a
                # general "does the fact mention some other number" test. Two
                # consequences make that fail-closed. An endpoint reaching this
                # arm is itself declared (membership passed), so it ALREADY
                # satisfies the PRD's first postcondition; and a citation
                # outside the declared set can never become a target anyway
                # (`_candidate_pool`'s intersection rule forbids it). Firing
                # there would emit a finding unactionable BY CONSTRUCTION —
                # polluting the rate leaf iota samples and raising an operator
                # WARNING for an endpoint with no observable defect. Same
                # rationale as the empty-scan guard it subsumes (non-empty
                # `cited_declared` implies non-empty `cited`), one step out.
                #
                # Because this arm is only reached when the endpoint's referent
                # IS declared and is NOT cited, a non-empty `cited_declared`
                # necessarily names a DIFFERENT declared referent — exactly the
                # mode (iii) shape. It also means the pool on this arm is
                # `cited & referents`, which never contains the endpoint, so
                # `_candidate_targets`' endpoint subtraction is now unreachable
                # from EITHER arm. It is retained deliberately as a structural
                # invariant at the single site that decides targets, so a future
                # third check cannot reintroduce a self-targeting repair.
                #
                # The MEMBERSHIP arm carries the SAME fail-closed principle, but
                # one layer down, in `_candidate_pool`: a fact that cites the
                # endpoint it landed on corroborates that attachment, so it never
                # falls back to the declared set for a target. That guard lives
                # with the evidence rule rather than here so both arms read ONE
                # site (INV-5) — see `_candidate_pool` for why the dominant
                # `source='metadata'` write shape depends on it.
                if endpoint_referent not in referent_set:
                    if (
                        endpoint_referent.project_id
                        and endpoint_referent.project_id
                        not in self._known_projects
                    ):
                        # RESTORES cancelled task 3335's guard-3 protection
                        # class in zeta's own idiom. Guard 3 died silently in
                        # the 3666 cherry-pick, and it is NOT portable: it asked
                        # whether the episode touched a node named 'Task N',
                        # while zeta inverts the direction and starts FROM an
                        # endpoint. So the class is restored, not the code.
                        #
                        # A qualified name whose project this instance has never
                        # heard of is far likelier to be a host:port, a version
                        # string or some other colon-shaped literal than a
                        # genuine cross-project reference — and this arm's
                        # target comes from the DECLARED set, so acting on one
                        # repoints a real edge onto a name nothing corroborates.
                        # The permissive scan is currently the ONLY thing
                        # protecting the live reify node 'localhost:3939';
                        # narrowing the producer (task 3881) would convert it
                        # from protected to repairable, which is why this guard
                        # is prerequisite to that narrowing.
                        #
                        # FAIL-CLOSED ON AN EMPTY REGISTRY, on purpose, matching
                        # `ReferentFinding.resolvable` defaulting to False: a
                        # service constructed with `known_projects={}` is a real
                        # configuration, and "permissive until populated" would
                        # leave it open. The registry arrives through the
                        # constructor's `known_projects=`, which is the
                        # injection point to look at if this ever skips more
                        # than expected.
                        #
                        # CONFINED TO THE MEMBERSHIP ARM. The pairing arm fires
                        # only when the endpoint IS declared, where the write
                        # itself vouched for the qualifier and it therefore
                        # carries no such signal. An own-project endpoint can
                        # never reach here at all: `local_referent` reclassifies
                        # a SELF-qualified spelling to the bare local referent,
                        # so its project_id is '' by the time this reads it.
                        #
                        # WHY A COUNT IS THE WHOLE STATS RECORD HERE, where the
                        # sibling plausibility guard refuses to be folded into
                        # `_candidate_pool` precisely to avoid "erasing the
                        # evidence that a junk referent was declared at all".
                        # The discriminator is WHERE THE EVIDENCE LIVES. There
                        # it is the DECLARED referent set: in-episode, and gone
                        # the moment this pass returns, so a record is the only
                        # copy. Here it is the ENDPOINT'S OWN NAME, already
                        # durable in the graph and re-read by every later scan
                        # — skipping it erases nothing and defers nothing.
                        #
                        # A `ReferentFinding` is also not a neutral note: it is
                        # eta's work queue, and its refusals land in
                        # `flagged_unrepairable` on the operator surface. Filing
                        # one would ASSERT the conflation this guard exists
                        # because we do not believe, so a fleet of host:port
                        # endpoints would read there as a scanner regression.
                        # The count carries the one thing a caller cannot
                        # re-derive — whether this guard fired at all, which is
                        # the question whose answer is actionable (an
                        # under-populated registry; remedy the constructor's `known_projects=`).
                        # The per-endpoint identity rides the INFO line below.
                        # If an operator ever needs to act per ENDPOINT rather
                        # than per registry, widen this stats record; do not
                        # fabricate a finding to carry it.
                        stats.endpoints_unregistered_qualifier += 1
                        logger.info(
                            'Referent verification skipped an endpoint whose '
                            'project qualifier is not a known project: %s',
                            {
                                'edge_uuid': edge_uuid,
                                'which_end': which_end,
                                'endpoint_name': endpoint_name,
                                'qualifier': endpoint_referent.project_id,
                            },
                        )
                        continue
                    check = 'set-membership'
                elif cited_declared and endpoint_referent not in cited:
                    check = 'per-edge-pairing'
                else:
                    continue

                candidates = _candidate_targets(
                    referents=referent_set,
                    cited=cited,
                    endpoint=endpoint_referent,
                    other_endpoint=other_referent,
                    ambiguous=ambiguous_referents,
                    source=referent_source,
                )
                resolvable = len(candidates) == 1
                if cited_names is None:
                    cited_names = tuple(
                        r.node_name
                        for r in sorted(cited, key=_referent_sort_key)
                    )
                stats.findings.append(ReferentFinding(
                    edge_uuid=edge_uuid,
                    which_end=which_end,
                    # ONE value fills both, and this is the ONLY site that
                    # constructs a finding: this pass is handed a group_id and
                    # no Scope, so the pair is ALIASED here by construction.
                    # See the `project_id` field docs for why the record keeps
                    # them apart anyway — the argument is about the durable row,
                    # not about this call.
                    group_id=group_id,
                    project_id=group_id,
                    check=check,
                    old_endpoint_uuid=endpoint_uuid,
                    old_endpoint_name=endpoint_name,
                    endpoint_referent=endpoint_referent,
                    referent_set=referent_names,
                    cited=cited_names,
                    intended_referent=candidates[0] if resolvable else None,
                    resolvable=resolvable,
                    reason='' if resolvable else _unresolvable_reason(
                        candidates,
                        pool=_candidate_pool(
                            referents=referent_set, cited=cited,
                            endpoint=endpoint_referent,
                            ambiguous=ambiguous_referents, source=referent_source,
                        ),
                        cited=cited,
                        endpoint=endpoint_referent,
                        other_endpoint=other_referent,
                        ambiguous=ambiguous_referents,
                        source=referent_source,
                    ),
                ))

        # SECOND PASS, deliberately: the lookup below is deferred to the
        # findings alone so the ~99.8% clean path issues ZERO extra queries
        # inside the per-group identity lock. One query per DISTINCT intended
        # referent, cached for this call.
        lookup_by_name: dict[str, tuple[str | None, bool]] = {}
        for index, finding in enumerate(stats.findings):
            if finding.intended_referent is None:
                continue
            name = finding.intended_referent.node_name
            if name not in lookup_by_name:
                lookup_by_name[name] = await self._intended_endpoint_uuid(
                    name, group_id=group_id,
                )
            # The DEGRADATION is cached with the uuid, not re-derived: two
            # findings pointing at the same intended referent share one lookup,
            # so they must share its verdict too — a second finding reading
            # `degraded=False` off a lookup that never re-ran would be exactly
            # the drift caching exists to avoid.
            endpoint_uuid, degraded = lookup_by_name[name]
            # `dataclasses.replace`, never mutation: the record is frozen
            # because it is evidence for destructive edge surgery.
            stats.findings[index] = dataclasses.replace(
                finding,
                new_endpoint_uuid=endpoint_uuid,
                uuid_lookup_degraded=degraded,
            )

        # THE CAP IS ON THE LOG AND ON NOTHING ELSE. Both counters below, the
        # durable row below them and `stats.findings` stay outside it entirely,
        # so suppression costs leaf iota no rate signal, leaf eta no finding and
        # the replay pass no diagnosis — see `_REFERENT_FINDING_WARN_CAP`.
        warned = 0
        suppressed = 0
        # Collected here, written ONCE below the loop — see the journal block
        # further down for why the batch and not a row per finding.
        to_journal: list[dict[str, Any]] = []
        for finding in stats.findings:
            # The two INV-2 surfaces no consumer has to parse a log for: the
            # process-lifetime counter leaf iota reads, and the return value
            # leaf eta reads in-process inside this same critical section.
            self._referent_finding_counts[finding.check] += 1
            if not finding.resolvable:
                self._referent_finding_counts['unresolvable'] += 1
            if finding.corroborated:
                # ALONGSIDE the check bucket, never instead of it: leaf iota
                # SUBTRACTS this axis from the membership rate, which needs the
                # denominator to still be there. See REFERENT_FINDING_AXES.
                self._referent_finding_counts['corroborated'] += 1
            # THE THIRD INV-2 SURFACE, and the only one that outlives the
            # process. The two above are in-memory: a finding fully diagnosed
            # here and not repairable by eta left NOTHING a later pass could
            # act on.
            #
            # ABOVE THE CAP, alongside the counters, because the cap is a log
            # VOLUME policy; a suppressed finding is still a diagnosis that has
            # to survive, and putting the write below it would discard exactly
            # the rows a storm makes most worth keeping.
            #
            # AFTER THE SECOND PASS, because that pass rebuilds each resolvable
            # finding by `dataclasses.replace` to stamp `new_endpoint_uuid` and
            # `uuid_lookup_degraded`; a row written earlier would persist a
            # payload missing the target the replay pass exists to act on.
            #
            # RESOLVABLE ONLY. The journal's sole declared consumer is the
            # phase-5 replay pass, which can act on nothing that names no
            # intended referent — an unresolvable row would be a permanent
            # backlog entry nothing could ever drain, and that case is already
            # served by the returned stats, the 'unresolvable' counter and the
            # WARNING below. Widening it is a one-predicate change if phase 5
            # ever wants the operator history.
            #
            # COLLECTED HERE, COMMITTED ONCE below the loop.
            if finding.resolvable:
                to_journal.append(finding.to_dict())
            # WARNING, not DEBUG — but NOT WARNING for every finding.
            #
            # WARNING is right for the shape this pass exists to catch. The task
            # calls out today's `logger.debug`-only ReconcileStats shape as
            # unacceptable here, and a misattached edge is a correctness defect
            # an operator should see.
            #
            # INFO is right for a CORROBORATED finding, and that is the other
            # half of the same rule. A fact that names the very node its edge
            # landed on is evidence the attachment is CORRECT:
            # `_candidate_pool`'s veto has already emptied its pool, so there is
            # nothing to act on, and the dominant legitimate write shape
            # produces it routinely (`resolve_referents` derives
            # `source='metadata'` from an agent's ambient task_id — "an agent
            # working on task 3668 legitimately writes memories about Task
            # 2500"). Warning about it is exactly the alert fatigue the pairing
            # arm's `cited_declared` narrowing already refused to create; this
            # is the membership arm keeping the same discipline the only way
            # open to it, since the PRD requires the finding be RECORDED.
            #
            # DEMOTED, NOT DROPPED. Discarding the line would be a fail-soft
            # path with nothing to hear it (INV-4); one level down, the evidence
            # is still there for anyone who goes looking.
            #
            # PER FINDING, never per episode: one episode routinely carries both
            # shapes, and an episode-level rule would swallow the defect.
            #
            # This line is the OPERATOR surface ONLY — it carries the structured
            # payload for legibility, but nothing parses it. The machine
            # surfaces are the counters above and `stats.findings`, and NEITHER
            # is affected by this level: a corroborated finding is counted and
            # returned in full regardless.
            #
            # CAPPED, and only on the warn-level half. One episode can carry
            # hundreds of edges, and `replay_from_store` re-writing a backlog
            # multiplies that across every episode in the queue — an unbounded
            # per-finding warning turns the surface that exists to make a defect
            # VISIBLE into the surface that buries every other line an operator
            # needs. Corroborated findings are demoted before the cap is
            # applied, so the budget is spent on findings that indicate a defect
            # rather than on the dominant legitimate ambient-task shape.
            if finding.corroborated:
                level = logging.INFO
            elif warned < _REFERENT_FINDING_WARN_CAP:
                level = logging.WARNING
                warned += 1
            else:
                suppressed += 1
                continue
            # THE PAYLOAD IS BUILT INSIDE THE LEVEL GUARD. `%s`-style lazy
            # formatting defers the STRING rendering, never the `to_dict()`
            # call that produces the argument — so an unguarded emission
            # allocates a dict per finding even on a process where the level is
            # off. `isEnabledFor` is what makes the uncapped INFO half above
            # genuinely free when nobody asked for it (precedent:
            # `orchestrator/src/orchestrator/scheduler.py::
            # Scheduler._phase_select_scored`), which matters here because that
            # half is the DOMINANT shape and this loop runs serialized inside
            # the per-group identity lock.
            #
            # THE BUDGET IS DELIBERATELY OUTSIDE THE GUARD. `warned` and
            # `suppressed` are a per-episode log-VOLUME policy, not a record of
            # what a particular handler happened to keep; deciding them on
            # handler configuration would make the aggregate line below count
            # differently on two processes reading the same episode, and would
            # silently uncap the log the moment a handler was reconfigured.
            if logger.isEnabledFor(level):
                logger.log(
                    level, 'Referent verification finding: %s',
                    finding.to_dict(),
                )

        if to_journal:
            # ONE COMMIT PER EPISODE, not one per finding. Every commit is a
            # `synchronous=FULL` fsync (~1-5 ms, and up to the journal's 5000 ms
            # busy_timeout under contention) taken while the per-group identity
            # lock serializes same-group writes, and the loop above has NO
            # ceiling on its findings — the warn cap is a log policy. Per
            # finding, a storm episode of 50-100 misattached ends would hold
            # that lock for 50-500 ms of fsyncs; batched, the whole episode
            # costs one. The ~99.8% clean path never reaches this line at all.
            #
            # NO GUARD HERE: `log_referent_findings` is fire-and-forget by
            # contract, so the already-committed episode write cannot be lost to
            # a journal fault (one guard, at one site). A `None` journal is
            # skipped silently because the counters remain the unconditional
            # INV-4 escape — a warning for an unconfigured journal would be a
            # storm, not a signal.
            #
            # An unreadable episode uuid journals as `''` rather than raising:
            # a row that cannot name its episode is still a diagnosis worth
            # keeping.
            await self._write_journal.log_referent_findings(
                to_journal,
                group_id=group_id,
                episode_uuid=write.episode_uuid or '',
            )

        if suppressed:
            # THE TRUNCATION ANNOUNCES ITSELF rather than the log simply
            # stopping. A silently shortened log is a fail-soft path with
            # nothing to hear it, which is exactly what INV-4 forbids: the
            # counter is the MACHINE half of that escape and this line is the
            # OPERATOR half, and a storm is precisely the condition in which the
            # operator half matters most. It carries the size of the storm and
            # its per-check shape, so what the suppressed lines would have shown
            # in aggregate is still legible.
            logger.warning(
                'Referent verification finding storm: %d further finding(s) '
                'suppressed from this episode after the first %d were logged '
                'individually; per-check totals for the episode: %s. Every '
                'finding is on the return value and in the counters — only the '
                'log is capped.',
                suppressed,
                _REFERENT_FINDING_WARN_CAP,
                {
                    check: sum(1 for f in stats.findings if f.check == check)
                    for check in REFERENT_CHECKS
                },
            )

        return stats

    async def _intended_endpoint_uuid(
        self, name: str, *, group_id: str
    ) -> tuple[str | None, bool]:
        """The uuid of the node *name* denotes, or ``None`` — never a write.

        ``get_nodes_by_exact_name`` SPECIFICALLY, because it is documented
        ``ro_query``-only and never raises on zero-or-many. zeta detects and must
        not write, which rules out ``ensure_entity_node`` (MINTS) and
        ``_resolve_or_create_entity`` (COLLAPSES) despite both being available
        and both being what leaf eta will use.

        ``len(rows) != 1`` yields ``None``, collapsing ABSENT and
        DUPLICATE-NAME-GROUP to the same answer on purpose: the PRD measured 38
        live name keys carrying more than one node, and zeta picking a survivor
        from such a group would pre-empt the identity-lock-held collapse that is
        ``_resolve_or_create_entity``'s job — while eta's ``ensure_entity_node``
        handles both cases identically anyway. ``None`` therefore means "eta
        resolves-or-mints", NEVER "unrepairable"; that is
        :attr:`ReferentFinding.resolvable`.

        Best-effort, mirroring ``_normalize_task_node_names``: a transient
        backend error degrades the uuid to ``None`` rather than losing the
        finding. Detection is the primary result and the uuid is an audit
        convenience, so a lookup failure must not cost the evidence.

        THE THIRD OUTCOME IS REPORTED, NOT COLLAPSED. The two paragraphs above
        describe DELIBERATE collapses — absent and duplicate-name-group are one
        answer because eta treats them as one. A backend that would not answer
        at all is a different thing entirely, and a bare ``None`` for it would
        make "could not look" indistinguishable from "not there". Hence the
        pair: the uuid, and whether the lookup was DEGRADED. See
        :attr:`ReferentFinding.uuid_lookup_degraded`; eta defers a degraded
        finding rather than resolving-or-minting off it
        (:meth:`_repair_edge_findings`).

        Returns:
            ``(uuid_or_None, degraded)``. ``degraded`` is ``True`` only for the
            exception path — a clean lookup returning zero or many rows is an
            ANSWER, and reports ``False``.
        """
        try:
            rows = await self._graphiti.get_nodes_by_exact_name(
                name, group_id=group_id,
            )
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.warning(
                'Failed to resolve intended referent %r to a node uuid during '
                'referent verification; recording the finding without one',
                name, exc_info=True,
            )
            return None, True
        return (rows[0]['uuid'] if len(rows) == 1 else None), False

    async def _repair_episode_referents(
        self, stats: ReferentStats, *, group_id: str, episode_uuid: str = ''
    ) -> ReferentRepairStats:
        """REPAIR the edge endpoints leaf zeta found on the wrong node.

        The write-time repair sub-pass (task 3672, PRD leaf eta). zeta
        (``_verify_episode_referents``) detects and records; this pass is the
        only WRITER, and it acts on nothing but zeta's structured findings — it
        re-derives no verdict of its own. Per resolvable finding:

        1. ``ensure_entity_node(intended.node_name)`` — resolve-or-mint the
           node the edge should hang off.
        2. ``reassign_edge(edge_uuid, <that uuid>, which_end=...)`` — move the
           one endpoint, losslessly and atomically.
        3. ``refresh_entity_summary`` as a BACKSTOP over step 2's own internal
           refresh (see the loop body).

        It runs inside ``_reconcile_episode_identity``, under
        ``_execute_graphiti_write``'s ``identity_lock`` hold.

        ``ensure_entity_node`` IS CALLED for every resolvable finding THAT
        SURVIVES THE REPAIR PATH'S PRE-WRITE GUARDS (see
        :meth:`_repair_edge_findings`), and its >=2-match arm REFUSES rather
        than collapses — it is called with ``merge_duplicates=False``. Within
        that, the call is unconditional: no branch of this pass skips it for a
        finding it is willing to repair, and ITS RETURN — never
        ``finding.new_endpoint_uuid`` — is the uuid handed to ``reassign_edge``.
        Three reasons, all of which still hold:

        * It is IDEMPOTENT: once the node exists, every later call takes the
          resolve path and mints nothing. A branch on ``new_endpoint_uuid is
          None`` would buy no round-trips worth having and would create a
          SECOND site that can disagree about what the edge should point at.
        * zeta returns ``None`` for BOTH "absent" and "duplicate-name group"
          (``_intended_endpoint_uuid``: ``len(rows) != 1`` yields ``None``, so
          zeta never pre-empts the identity decision), and this pass does not
          re-derive the distinction zeta explicitly declined to make: it hands
          the name to ``ensure_entity_node`` and lets the backend, reading under
          the lock, mint the absent one and REFUSE the duplicate-name group.
        * It re-reads from the graph under the lock, so the target is
          corroborated at WRITE time rather than taken from a lookup made a few
          statements earlier. zeta's ``new_endpoint_uuid`` is demoted to what
          its own docstring already calls it: an audit convenience.

        THE PRE-WRITE GUARDS — which findings are recorded and left alone
        rather than repaired, in what order, and under which outcome — are
        listed once, in :meth:`_repair_edge_findings`, where they are
        evaluated.

        WHY A DUPLICATE-NAME GROUP IS REFUSED HERE AND COLLAPSED ELSEWHERE.
        The >=2-match ``merge_entities`` collapse remains licensed on exactly
        one path, the episode-write dedup of the PRD's seam S1 (see
        ``plans/fm-memory-identity-prd.md``, whose S1 scope amendment names this
        task) — and that path reaches ``_resolve_or_create_entity`` DIRECTLY,
        never ``ensure_entity_node``. A repair is not that path: collapsing two
        same-named nodes is irreversible, and doing it as a SIDE EFFECT of
        moving an edge is precisely what Ratified Decision 1 forbids. Hence
        ``merge_duplicates=False`` at this call site.

        INV-3 CORROBORATE-BEFORE-ACTING is preserved by DELEGATION, not by a
        second check here. ``reassign_edge`` re-reads BOTH endpoints from
        topology (a directed MATCH) and returns ``moved=False`` without issuing
        any write when the end already points at the target — so its report
        outranks zeta's in-memory snapshot, and the record's
        ``old_endpoint_uuid`` is read back from it rather than copied from the
        finding. This pass must therefore never pre-read or second-guess an
        endpoint itself: a second read would be a second answer that can
        disagree with the one the write actually used.

        WHY THE PASS NEEDS THE EPISODE'S IDENTITY. The emptied-node cleanup's
        guard claims to distinguish "the node was MINTED by this very episode
        out of the mis-resolved reference alone" from "the project GENUINELY
        OWNS the task". Until it was given ``episode_uuid`` it had no datum
        capable of making that distinction — it inferred mintedness from
        valid-edge emptiness, which is a different and much weaker proposition
        (see :meth:`_cleanup_emptied_nodes`, condition 4). The identifier is
        threaded straight down to that guard and used nowhere else.

        ``episode_uuid`` is KEYWORD-ONLY and DEFAULTED so the parameter is
        purely additive: existing direct callers are unaffected, and anything
        that forgets to pass it degrades to the STRICT, more-conservative
        predicate rather than a looser one. ``''`` does not mean "no exclusion
        is needed"; it means "we could not establish which episode this is, so
        exclude nothing and refuse more deletions" — the fail-closed direction,
        consistent with :attr:`ReferentFinding.resolvable` defaulting to
        ``False``. See :meth:`EpisodeWriteResult.from_graphiti` for how run() extracts it.

        Args:
            stats: zeta's ``ReferentStats`` for this episode, consumed verbatim.
            group_id: The project graph, which is also the project_id.
            episode_uuid: UUID of the episode whose write is in flight, used
                ONLY by the emptied-node cleanup's fourth condition. ``''``
                (the default) is the fail-closed value.

        Returns:
            A ``ReferentRepairStats`` carrying one record per finding —
            including the ones deliberately left alone.
        """
        repair_stats = ReferentRepairStats()

        # Grouped by edge FIRST, so the degenerate predicate is evaluated once
        # per edge BEFORE any backend call for that edge. dict preserves
        # insertion order, so findings are still processed in zeta's order.
        findings_by_edge: dict[str, list[ReferentFinding]] = {}
        for finding in stats.findings:
            findings_by_edge.setdefault(finding.edge_uuid, []).append(finding)

        # uuid -> the name this episode's result reported for that node, the
        # only thing the cleanup's canonical-label guard has to parse. Keyed by
        # the FINDING's uuid: when `reassign_edge`'s topology re-read disagrees
        # with it, we have no name for the node that actually lost the edge,
        # and no name means no deletion (fail closed).
        endpoint_names: dict[str, str] = {
            f.old_endpoint_uuid: f.old_endpoint_name for f in stats.findings
        }

        for edge_uuid, edge_findings in findings_by_edge.items():
            if self._is_degenerate_edge(edge_findings):
                # Skip the edge WHOLE — never half-move it. One warning naming
                # the edge and BOTH endpoint node uuids, because "which edge,
                # which nodes" is the whole of what a human needs to decide
                # this case by hand (NEVER GUESS: recorded, left alone).
                logger.warning(
                    'Referent repair: skipping degenerate edge %s WHOLE — both '
                    'ends would sit on one node (endpoints %s); repairing '
                    'either end alone would leave the edge half-attributed, '
                    'and repairing both would fold it into a self-referential '
                    'RELATES_TO. Recorded and left alone: %s',
                    edge_uuid,
                    sorted({f.old_endpoint_uuid for f in edge_findings}),
                    [f.to_dict() for f in edge_findings],
                )
                for finding in edge_findings:
                    repair_stats.repairs.append(ReferentRepair(
                        edge_uuid=finding.edge_uuid,
                        which_end=finding.which_end,
                        outcome=RepairOutcome.DEGENERATE,
                        old_endpoint_uuid=finding.old_endpoint_uuid,
                        check=finding.check,
                        reason=(
                            'both ends of this edge would sit on one node; '
                            'skipped whole rather than half-moved'
                        ),
                    ))
                continue

            await self._repair_edge_findings(
                edge_findings, repair_stats, group_id=group_id,
            )

        await self._cleanup_emptied_nodes(
            repair_stats, endpoint_names,
            group_id=group_id, episode_uuid=episode_uuid,
        )

        streak = self._record_referent_repair_pass(
            stats, repair_stats, group_id=group_id,
        )
        if streak is not None and streak >= self._repair_streak_threshold:
            await self._escalate_referent_repair_storm(
                repair_stats, group_id=group_id, streak=streak,
            )

        return repair_stats

    def _record_referent_repair_pass(
        self,
        stats: ReferentStats,
        repair_stats: ReferentRepairStats,
        *,
        group_id: str,
    ) -> int | None:
        """Fold one completed repair pass into the INV-4 escape hatch.

        Two independent things, deliberately kept apart:

        THE PROCESS-LIFETIME TOTALS accumulate unconditionally — monotonic
        counters leaf iota samples and differences.

        THE PER-GROUP STREAK counts CONSECUTIVE EPISODES that needed a repair,
        and its update rule is a four-way branch, evaluated in this order:

        * ``repaired >= 1`` -> ``+1``, by exactly one however many endpoints
          moved. The streak's unit is the EPISODE; the per-episode repair count
          rides separately in :attr:`ReferentRepairStats.repaired` and is
          carried into the escalation's evidence. Making the increment
          proportional would let a single wide episode breach the threshold on
          its own, which is precisely the "one bad write" case this alarm is
          not for.
        * zero repairs and at least one ``'failed'`` record -> UNCHANGED, and
          the key is not created. An infrastructure fault (a write the backend
          refused, or a repair deferred on a degraded target lookup) is no
          evidence either way: resetting on it would let a FalkorDB blip
          mid-storm disarm the alarm, and incrementing on it would let an
          outage page as a scanner regression.
        * zero repairs but ``endpoints_checked > 0`` -> ends the run. THE
          POSITIVE HEALTH SIGNAL: we looked at this episode's edge endpoints and
          none needed moving.
        * zero repairs and ``endpoints_checked == 0`` -> UNCHANGED, and the key
          is not even created.

        THE ASYMMETRY IS THE POINT, and it is copied from
        ``MergeWorker._record_runner_recovered``, which pops a host's
        unavailability entry only on a SUCCESSFUL probe — never on the mere
        absence of a failure. Here the analogue of "no failure observed" is an
        episode that declared no referents, produced no edges, or yielded no
        findings: the pass ran, looked at nothing, and returned. That is no
        evidence of health, and clearing the streak on it would make the alarm
        structurally UNREACHABLE — the measured base rate is ~0.22% of live
        task-mentioning edges, so the overwhelming majority of episodes check
        nothing, and any one of them interleaved between two repairs would zero
        a streak that can then never reach ten.

        Only ``repaired`` (``outcome == 'repaired' and moved``) counts toward
        the streak. A ``moved=False`` result is ``reassign_edge``'s
        corroborate-before-acting no-op — the edge was ALREADY correct — and
        ``'unrepairable'``/``'degenerate'``/``'failed'`` are a refusal, a
        refusal, and an infrastructure fault respectively. None of the four is
        evidence that the resolver is producing wrong endpoints, and counting
        any of them would let a FalkorDB outage page as a scanner regression.

        Returns:
            The group's streak AFTER the increment, when this pass incremented
            it — i.e. the reading the storm gate thresholds. ``None`` on the
            other three arms. Returning the value rather than having the caller
            re-read the streak is what keeps the gate from firing on a pass that
            merely LEFT a breached streak in place: an episode that checked
            nothing performs no repair, so it must not re-page an alarm it
            produced no evidence for.
        """
        self._referent_repair_counts['repaired'] += repair_stats.repaired
        self._referent_repair_counts['flagged_unrepairable'] += (
            repair_stats.flagged_unrepairable
        )
        self._referent_repair_counts['failed'] += repair_stats.failed
        self._referent_repair_counts['nodes_minted'] += repair_stats.nodes_minted
        self._referent_repair_counts['nodes_deleted'] += repair_stats.nodes_deleted

        if repair_stats.repaired:
            return self._referent_repair_streaks.failure(group_id).count
        if repair_stats.failed:
            return None
        if stats.endpoints_checked:
            self._referent_repair_streaks.success(group_id)
        return None

    async def _escalate_referent_repair_storm(
        self,
        repair_stats: ReferentRepairStats,
        *,
        group_id: str,
        streak: int,
    ) -> None:
        """Fire the INV-4 repair-storm alarm for *group_id*.

        THE PREDICATE IS ``streak >= threshold``, NOT ``==``, and the caller
        spells it inline. Every subsequent breach re-enters here; collapsing a
        sustained storm to ONE operator entry is the ESCALATOR's job, via its
        pending-anchor dedupe fold. That is the same division of labour
        ``merge_liveness`` uses — ``_record_runner_unavailable`` returns
        ``streak >= threshold`` on every episode and the filing side folds — and
        it is the robust arrangement: a counter that fired only on the exact
        boundary would go permanently silent if one breach were ever missed
        (a filing failure, a restart, a config change to the threshold), and
        nothing downstream would notice the alarm had been disarmed.

        ``orchestrator.critical_gate.critical_filing_gate`` is the canonical
        spelling of this predicate and is deliberately NOT imported: fused-memory
        depends on ``dark-factory-shared`` only, and the sole orchestrator
        imports anywhere under ``fused_memory/`` are lazy, optional and confined
        to ``reconciliation/sandbox_guard.py``. Taking a hard dependency on the
        orchestrator package to reuse a one-line comparison would invert that
        layering for no gain. INV-5's no-lockstep-duplication concern does not
        bite here either, because ``>=`` is not a VOCABULARY — there is nothing
        two sites must agree byte-for-byte about, unlike
        :class:`RepairOutcome` above, which is exactly why that one
        does live at a single normative site.

        ``asyncio.to_thread`` IS LOAD-BEARING — do not re-inline the escalation
        hop. ``EscalationQueue`` construction, its queue-directory scan and its
        fsync-flushed write are blocking filesystem I/O; called directly from
        this coroutine they would run ON the event loop and stall every other
        concurrent memory write for their duration. That warning and its
        precedent are already recorded on ``_check_memory_metadata`` in this
        file ("ASYNC ON PURPOSE — do not re-inline the escalation hop"), and the
        ported module (``middleware/candidate_key_escalation``) carries its
        never-raise contract over but not its synchronous-caller assumption.
        It is AWAITED rather than fire-and-forgotten so the call can never
        outlive the write or be dropped by task GC.

        The per-group IDENTITY LOCK IS STILL HELD across that hop, which is
        accepted rather than overlooked. It is tolerable because this path runs
        only at ``streak >= 10`` — an already-anomalous condition, not the
        steady state — and because it folds to a single ``get_by_task`` read
        the moment one escalation is open, so a sustained storm does not
        repeatedly pay for a full filing.

        PROJECT ROOT resolution is ``self._known_projects[group_id]`` and has NO
        FALLBACK. graphiti's ``group_id`` IS the ``project_id`` (models/scope.py),
        so that map is the correct and only answer. Falling back to
        ``config.taskmaster.project_root`` is explicitly forbidden by the mem0
        storm escalator's docstring and for the reason it gives: that field
        defaults to ``'.'``, so the fallback files into the SERVER'S CWD, where
        no operator is watching, and reports success doing it — a silent
        misfile is strictly worse than a logged refusal, because it also
        destroys the evidence that the alarm ever fired.

        NEVER RAISES a generic exception. The repairs this is complaining about
        have already committed to the graph, and this runs inside the reconcile
        chain of an episode whose write is already durable — failing that chain
        because the COMPLAINT about it failed would turn a heads-up into an
        outage. Belt to the escalator's own never-raise braces, matching the
        guard discipline every best-effort hop in this file uses;
        ``CancelledError`` / ``KeyboardInterrupt`` / ``SystemExit`` still
        propagate.
        """
        project_root = self._known_projects.get(group_id)
        if not project_root:
            # A REFUSAL, never a guess. Structured so the operator who finds
            # this line has everything the escalation would have carried.
            logger.warning(
                'referent repair storm in group_id=%r (streak=%d, threshold=%d, '
                '%d repair(s) this episode) could NOT be escalated: the group '
                'is absent from `_known_projects`, so no project queue can be '
                'resolved. Not falling back to config.taskmaster.project_root '
                '(it defaults to the server cwd, where nobody is watching). '
                'Repairs continue. Records: %s',
                group_id, streak, self._repair_streak_threshold,
                repair_stats.repaired,
                [r.to_dict() for r in repair_stats.repairs],
            )
            return

        try:
            await asyncio.to_thread(
                emit_referent_repair_storm_escalation,
                project_root,
                project_id=group_id,
                streak=streak,
                threshold=self._repair_streak_threshold,
                repairs=repair_stats.repaired,
                records=[r.to_dict() for r in repair_stats.repairs],
            )
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.warning(
                'referent repair storm alarm for group_id=%r (streak=%d) could '
                'not be filed; the repairs themselves already committed and are '
                'unaffected',
                group_id, streak, exc_info=True,
            )

    async def _cleanup_emptied_nodes(
        self,
        repair_stats: ReferentRepairStats,
        endpoint_names: Mapping[str, str],
        *,
        group_id: str,
        episode_uuid: str = '',
    ) -> None:
        """Delete the nodes THIS PASS emptied — under four conditions, all required.

        Runs AFTER every reassignment for the episode, because a node is only
        empty once every edge that was going to leave it has left.

        THE TWO SITUATIONS THE NODE CAN BE IN, and why the guard is this narrow:

        * The project GENUINELY OWNS the task. The node keeps its pre-existing
          edges after the repair, so the emptiness check fails and it is never
          touched. Deleting a real task entity to fix an attribution error
          would be a far more damaging bug than the one being fixed.
        * The node was MINTED by this very episode out of the mis-resolved
          reference alone. The repair leaves it edgeless and semantically
          wrong, and it would otherwise persist as a phantom entity that future
          writes keep re-colliding with — leaving the fix only half-working
          and, per the PRD's "coupling" section, keeping the duplicate-name key
          that disables ``dedup_helpers``' deterministic exact-match protection.

        THE FOUR CONDITIONS, in the order they are evaluated — the two free
        local checks first, then the cheap typed query, then the new untyped
        degree query, so the ~99.8% clean path pays nothing extra inside the
        identity lock:

        1. This pass moved at least one endpoint OFF the node — an
           ``outcome='repaired'`` record with ``moved=True``. A ``moved=False``
           no-op emptied nothing, so it is not even a candidate and neither
           query is issued for it. The node that GAINED the edge is never a
           candidate either; deleting the repair target would undo the repair.
        2. Its name parses as a canonical task label —
           :func:`~fused_memory.utils.canonical_labels.parse_node_name`, the
           single normative label vocabulary (PRD leaf beta), reused here
           rather than respelled as a regex at the delete site. That function
           is ANCHORED by design, so a node merely MENTIONING a task
           ('Task 42 orchestrator') returns ``None`` and survives. This is the
           guard where a drifting pattern would delete a real entity, which is
           exactly the duplication INV-5 exists to prevent.
        3. ``get_valid_edges_for_node`` returns empty.
        4. :meth:`GraphitiBackend.count_foreign_relationships` returns 0 — the
           node has NO relationship of ANY type or validity other than THIS
           episode's own ``MENTIONS`` link.

        WHY CONDITION 4 EXISTS, AND WHAT CONDITION 3 ALONE COULD NOT
        DISTINGUISH. Conditions 1-3 do not test the proposition this guard's
        stated intent claims, and the gap is a confirmed data-loss defect, not
        a theoretical one:

        * ``get_valid_edges_for_node`` is ``MATCH (n:Entity {uuid:$uuid})
          -[e:RELATES_TO]-() WHERE e.invalid_at IS NULL``. It sees ONLY
          currently-valid ``RELATES_TO``, and is blind both to INVALIDATED
          ``RELATES_TO`` history and to ``MENTIONS`` from Episodic nodes.
        * ``delete_entity_node`` issues a bare ``MATCH (n:Entity {uuid:$uuid})
          DETACH DELETE n``, destroying EVERY relationship — all of the above
          included.
        * ``parse_node_name`` cannot help, because a genuine ``Task N`` node
          passes it BY CONSTRUCTION: it is exactly a canonical task label.

        The exposure is reachable inside ONE critical section.
        :meth:`_invalidate_stale_superseded_ttl_edges` is sub-pass FOUR of the
        same ``_reconcile_episode_identity`` chain and exists precisely to
        invalidate same-subject superseded edges; this cleanup is sub-pass
        EIGHT. So a real, project-owned ``Task N`` node whose facts were
        TTL-invalidated at pass 4 reads as "empty" at pass 8 the moment this
        pass moves its one remaining valid edge away — and would be
        irreversibly deleted with its full temporal history.

        WHAT ``force=False`` DOES AND DOES NOT SUPPLY. The delete goes through
        :meth:`GraphitiBackend.delete_entity` with ``force=False``, never the
        lower-level ``delete_entity_node``, and that argument still guards a
        genuine RACE on VALID edges — a node that gains a live edge between our
        read and the delete — turning the lost race into an
        ``ActiveEdgesError`` refusal. That is worth keeping.

        It is NOT, however, "a second, INDEPENDENT check" of the emptiness this
        cleanup is predicated on, as this docstring previously claimed:
        ``delete_entity`` re-checks by calling ``get_valid_edges_for_node`` —
        the SAME query — so it is blind to exactly what condition 4 exists to
        see. A same-query recheck cannot see what the first query missed.
        Condition 4 is the only thing standing between this cleanup and
        destroying a real entity's temporal history.

        ``delete_entity_node`` issues a bare DETACH DELETE with no edge guard
        and no neighbour refresh, so using it would mean re-implementing both.

        CONDITION 4 IS THE CONSERVATIVE DIRECTION BY CONSTRUCTION. Its two
        imprecisions both only ever REFUSE a delete: an undirected self-loop
        double-counts, and an unresolved ``episode_uuid`` of ``''`` drops the
        exclusion entirely (see :meth:`EpisodeWriteResult.from_graphiti`). If it ever fires
        more often than expected, the correct response is to INVESTIGATE THE
        NODE — something is attached to it that nobody expected — never to
        relax the predicate.

        The stamp back onto the matching records uses
        :func:`dataclasses.replace`, never mutation — the record is frozen
        because it is evidence for destructive edge surgery.
        """
        candidates: list[str] = []
        for record in repair_stats.repairs:
            if record.outcome != 'repaired' or not record.moved:
                continue
            uuid = record.old_endpoint_uuid
            if uuid in candidates:
                continue
            name = endpoint_names.get(uuid, '')
            if not name or parse_node_name(name) is None:
                continue
            candidates.append(uuid)

        for uuid in candidates:
            try:
                remaining = await self._graphiti.get_valid_edges_for_node(
                    uuid, group_id=group_id,
                )
                if remaining:
                    continue
                # CONDITION 4, and the only thing standing between this cleanup
                # and destroying a real entity's temporal history. Runs LAST
                # because it is the most expensive: an untyped degree query,
                # issued only for candidates that already passed the two free
                # local checks and the cheap typed one.
                foreign = await self._graphiti.count_foreign_relationships(
                    uuid, group_id=group_id, episode_uuid=episode_uuid,
                )
                if foreign:
                    logger.info(
                        'Referent repair: not deleting emptied node %s — it '
                        'still has %d relationship(s) that a DETACH DELETE '
                        'would destroy (invalidated RELATES_TO history, or '
                        'MENTIONS from an episode other than %r). The endpoint '
                        'move stands; the node does too',
                        uuid, foreign, episode_uuid,
                    )
                    continue
                await self._graphiti.delete_entity(
                    uuid, group_id=group_id, force=False,
                )
            except ActiveEdgesError:
                # A LOST RACE, not a failure: the node gained an edge between
                # our read and the delete, and force=False refused. Exactly
                # what that argument is for. INFO, because the outcome is
                # correct — the node is still there and still has an edge.
                logger.info(
                    'Referent repair: not deleting emptied node %s — it '
                    'gained a valid edge between the emptiness check and the '
                    'delete, and delete_entity(force=False) refused',
                    uuid,
                )
                continue
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                # PER-CANDIDATE, and guarded SEPARATELY from the reassignments
                # above rather than sharing the outer `_run_pass`. `_run_pass`
                # substitutes an EMPTY ReferentRepairStats on a raise, which
                # would discard the structured record of every reassignment
                # that had ALREADY COMMITTED to the graph — reporting zero
                # repairs for an episode that performed several. That is the
                # exact silent-degradation shape INV-2 and the
                # no-silent-fail-soft invariant rule out. Cleanup is
                # opportunistic hygiene; the reassignment is the correctness
                # fix, and their failure domains must not be shared.
                #
                # Per-candidate so one node whose emptiness cannot be read does
                # not strand every other phantom node behind it.
                logger.warning(
                    'Referent repair: emptied-node cleanup failed for node %s; '
                    'the endpoint move(s) that emptied it already committed '
                    'and stand, but the node may remain as a phantom entity',
                    uuid, exc_info=True,
                )
                continue
            logger.info(
                'Referent repair: deleted emptied node %s (%r) — this pass '
                'moved its last edge off it',
                uuid, endpoint_names.get(uuid, ''),
            )
            for index, record in enumerate(repair_stats.repairs):
                if (
                    record.outcome == RepairOutcome.REPAIRED and record.moved
                    and record.old_endpoint_uuid == uuid
                ):
                    repair_stats.repairs[index] = dataclasses.replace(
                        record, deleted_emptied_node=uuid,
                    )

    @staticmethod
    def _is_degenerate_edge(findings: list[ReferentFinding]) -> bool:
        """Would repairing this edge's findings fold it into a self-loop?

        ONE predicate, evaluated once per edge BEFORE any backend call for that
        edge — deliberately NOT an ``except ValueError`` around
        ``reassign_edge``. That primitive does refuse a move whose new endpoint
        equals the endpoint left in place, but by the time it raises, the FIRST
        end has already committed: the half-attributed edge the rule exists to
        prevent has already happened, and the exception arrives too late to be
        a guard. Deciding before any write is the only formulation that can
        "skip the edge whole".

        Two shapes, both reachable, both producing the identical outcome:

        LITERAL — two findings share an ``old_endpoint_uuid``. Both ends
        already sit on the node being repaired away from, i.e. a self-loop on
        the wrong node. Not hypothetical:
        :meth:`GraphitiBackend.get_valid_edges_for_node`'s own docstring
        documents that an A->A ``RELATES_TO`` edge exists in this graph and
        double-matches its undirected query.

        PROJECTED — two RESOLVABLE findings share an ``intended_referent``. The
        two moves would converge both ends onto one node. Equally reachable
        through zeta's rules: ``_candidate_targets`` subtracts ``endpoint`` and
        ``other_endpoint``, neither of which removes a THIRD referent that both
        ends would legitimately move onto. This is the SAME predicate evaluated
        on post-repair endpoints, which is why it lives here as one extra
        comparison rather than as a second guard that could drift.

        Comparing the intended ``node_name`` rather than a resolved uuid is
        equivalent and available BEFORE the mint: ``ensure_entity_node`` keys
        on the NAME, so two findings converge on one node exactly when their
        referents render the same ``node_name``.

        THE COMPARISON IS ON THE RENDERED NAME, NOT ON THE ``Referent``.
        Those are not the same test. :attr:`Referent.node_name` returns
        ``f'{project_id}:{number}'` whenever ``project_id`` is non-empty,
        IGNORING ``kind`` entirely — so two ``Referent``s differing only in
        ``kind`` render the SAME node name while comparing unequal as frozen
        dataclasses. Comparing the objects would therefore miss a convergence
        the mint will then actually perform. It happens to be unobservable
        today only because ``canonical_labels.KIND_LABELS`` has exactly one
        entry, and this is a pre-write safety gate for destructive edge
        surgery — the post-hoc ``reassign_edge`` ValueError arrives too late to
        substitute for it — so it must not silently depend on that.

        Resolvable findings only, on the projected arm: a finding eta will
        never act on cannot converge with anything.
        """
        if len(findings) < 2:
            return False
        endpoints = [f.old_endpoint_uuid for f in findings]
        if len(set(endpoints)) < len(endpoints):
            return True
        targets = [
            f.intended_referent.node_name for f in findings
            if f.resolvable and f.intended_referent is not None
        ]
        return len(set(targets)) < len(targets)

    async def _repair_edge_findings(
        self,
        findings: list[ReferentFinding],
        repair_stats: ReferentRepairStats,
        *,
        group_id: str,
    ) -> None:
        """Run the repair sequence for one non-degenerate edge's findings.

        Split out from :meth:`_repair_episode_referents` so the pre-write
        degenerate predicate reads as a gate on the whole edge rather than as
        another branch inside the per-finding loop.

        FOUR PRE-WRITE DISPOSITIONS, in the order they are evaluated. Each
        RECORDS the finding and moves on — none drops it — and all four stop
        before anything is written:

        1. ZETA-UNRESOLVABLE — no target was determined at all. Carries zeta's
           own ``reason`` verbatim (NEVER GUESS, the structural default).
        2. DEGRADED-LOOKUP DEFERRAL — a target WAS determined, but zeta's
           lookup of its node was degraded
           (:attr:`ReferentFinding.uuid_lookup_degraded`), so neither resolving
           nor minting is grounded. Deferred BEFORE ``ensure_entity_node``.
        3. IMPLAUSIBLE TARGET — a target WAS determined, from the whole-set
           fallback, and it is not one this pass may mint a node for
           (:func:`_implausible_target_reason`). Refused BEFORE
           ``ensure_entity_node``, so the phantom node is never minted.
        4. DUPLICATE-NAME REFUSAL — the target name resolves to two or more
           nodes, and collapsing them is not this path's act to make. The
           backend's guard: ``ensure_entity_node`` raises
           ``AmbiguousEntityError`` and the write block's arm catches it.

        The three refusals (1, 3, 4) record ``outcome='unrepairable'`` — the
        edge was left alone — and are distinguishable by ``reason``, which is
        the field that exists to say why; the outcome vocabulary is
        deliberately not widened. Disposition 2 records ``'failed'``: it is the
        backend not answering, not a refusal, and keeping refusals out of
        ``'failed'`` is what leaves that bucket meaning a FalkorDB outage.

        TWO GUARDS PER FINDING, NOT ONE, split at the commit point. The first
        wraps ``ensure_entity_node`` + ``reassign_edge`` — everything that can
        fail with NOTHING written — and its generic ``except`` records
        ``'failed'``; disposition 4's ``AmbiguousEntityError`` is peeled off
        AHEAD of that one, because a refusal is not a fault (see the arm's own
        comment). The second guard wraps only the post-write summary backstop,
        whose failures cannot un-write the move that already landed and
        therefore must not be able to book it as ``'failed'``. Sharing one
        ``except`` across the commit point is what would let a cosmetic
        post-write problem report an episode's real repair as an infrastructure
        fault that did nothing.
        """
        for finding in findings:
            intended = finding.intended_referent
            if not finding.resolvable or intended is None:
                # NEVER GUESS, as the STRUCTURAL default rather than a branch
                # this pass chose to add. `ReferentFinding.resolvable` already
                # DEFAULTS to False — zeta made fail-closed structural, so a
                # finding is unrepairable unless something positively
                # determined a target — and this arm is what honours it.
                #
                # The PRD's boundary row, verbatim: "Unary fact, no correct
                # target: flagged, recorded, left unrepaired". Its live case is
                # the fact "Umbrella task 2519 was filed and then cancelled to
                # avoid orphaning its vector" sitting on the `Task 2520` node —
                # the fact names exactly ONE task and it is not the one the
                # edge landed on, so there is no second candidate to move it
                # to and any target eta picked would be invented.
                #
                # The RECORD EXISTING AT ALL is the point. A dropped finding
                # and a repaired one are indistinguishable to leaf iota's rate
                # and to an operator reading the audit; an 'unrepairable'
                # record carrying zeta's own `reason` is the evidence a human
                # uses to decide the case by hand. The reason is copied
                # VERBATIM rather than paraphrased — a paraphrase is a second
                # site that can drift from the rule that actually fired.
                #
                # `intended is None` is folded in here rather than crashed on:
                # zeta forbids that shape (a resolvable finding always names a
                # referent) but the TYPE permits it, and fail-closed means an
                # impossible shape becomes a refusal, never a guess.
                repair_stats.repairs.append(ReferentRepair(
                    edge_uuid=finding.edge_uuid,
                    which_end=finding.which_end,
                    outcome=RepairOutcome.UNREPAIRABLE,
                    old_endpoint_uuid=finding.old_endpoint_uuid,
                    check=finding.check,
                    reason=finding.reason,
                ))
                continue

            if finding.uuid_lookup_degraded:
                # DEFERRED, not resolved-or-minted off a lookup that could not
                # look. Why this books 'failed': RepairOutcome's 'failed'
                # bullet.
                logger.warning(
                    'Referent repair DEFERRED for edge %s (%s end): the lookup '
                    'of target %r was degraded, so the edge is left unrepaired '
                    'and recorded as failed: %s',
                    finding.edge_uuid, finding.which_end, intended.node_name,
                    finding.to_dict(),
                )
                repair_stats.repairs.append(ReferentRepair(
                    edge_uuid=finding.edge_uuid,
                    which_end=finding.which_end,
                    outcome=RepairOutcome.FAILED,
                    old_endpoint_uuid=finding.old_endpoint_uuid,
                    check=finding.check,
                    intended_referent=intended.node_name,
                    reason=(
                        f'the lookup of repair target {intended.node_name!r} '
                        'was DEGRADED (the backend did not answer), so whether '
                        'that node exists is unknown; the repair is deferred '
                        'rather than resolving-or-minting off an incomplete read'
                    ),
                ))
                continue

            if not finding.target_cited:
                # TARGET PLAUSIBILITY, and it must refuse BEFORE the write
                # below — that ordering is the whole user-observable signal.
                # `ensure_entity_node` resolves-or-MINTS, so reaching it with an
                # implausible target is how a phantom node gets created with a
                # real edge repointed onto it. Refusing here means it is never
                # minted at all, rather than minted and then regretted.
                #
                # THE GATE IS `not finding.target_cited` because the target came
                # from `_candidate_pool`'s whole-set FALLBACK exactly when the
                # fact does not cite it — the pool is `cited & referents`
                # whenever that intersection is non-empty, so a fallback target
                # can never be in `cited` and an intersection target always is.
                # See that property's docstring for the derivation. The
                # intersection arm is deliberately untouched: a fact that NAMES
                # the target is materially stronger evidence than the whole
                # declared set.
                #
                # `target_node_exists` READS `finding.new_endpoint_uuid` rather
                # than issuing a fresh `get_nodes_by_exact_name`. zeta's lookup
                # was made under the SAME `identity_lock(group_id)`
                # critical section a few statements earlier with no intervening
                # writer, and this method ALREADY reads that same field at this
                # same site for `minted=` — so this is a second read of an
                # existing dependency, not a new one, and it costs no round-trip
                # inside the lock where every query serializes same-group
                # writes. A stale `None` can only ever REFUSE: it covers absent
                # and duplicate-name group, and in both cases the direction is
                # fail-closed. (The duplicate-name case is refused twice over —
                # the DUPLICATE-NAME REFUSAL below would refuse it too.) A
                # degraded lookup never reaches here: it was deferred above, so
                # this guard never reads an existence answer nobody could check.
                # This is EVIDENCE, not the repair TARGET: the target still
                # comes from `ensure_entity_node`'s return, so the standing
                # objection to branching on `new_endpoint_uuid` — "a SECOND site
                # that can disagree about what the edge should point at" — does
                # not apply.
                reason = _implausible_target_reason(
                    intended,
                    known_projects=self._known_projects,
                    target_node_exists=finding.new_endpoint_uuid is not None,
                )
                if reason:
                    logger.warning(
                        'Referent repair REFUSED for edge %s (%s end, endpoint '
                        '%r): the nominated target %r is not plausible, so the '
                        'edge is left unrepaired and recorded as such. %s',
                        finding.edge_uuid, finding.which_end,
                        finding.old_endpoint_name, intended.node_name, reason,
                    )
                    repair_stats.repairs.append(ReferentRepair(
                        edge_uuid=finding.edge_uuid,
                        which_end=finding.which_end,
                        outcome=RepairOutcome.UNREPAIRABLE,
                        old_endpoint_uuid=finding.old_endpoint_uuid,
                        check=finding.check,
                        intended_referent=intended.node_name,
                        reason=reason,
                    ))
                    continue

            # PER-FINDING containment, not per-pass: each finding names a
            # distinct (edge, end), so one failure carries NO information about
            # the others, and aborting the batch would leave the graph in a
            # state neither zeta's findings nor eta's records describe. A batch
            # of independent edge repairs must be able to make partial
            # progress.
            #
            # `'failed'` is a THIRD disposition, distinct from BOTH
            # `'repaired'` and `'unrepairable'`: unrepairable means we REFUSED
            # TO GUESS, failed means we TRIED and the backend did not
            # cooperate. Conflating them would let a FalkorDB outage read as a
            # scanner regression in leaf iota's rate, and would feed a false
            # repair-storm streak whose whole claim is that the scanner or the
            # resolver has REGRESSED.
            try:
                target_uuid = await self._graphiti.ensure_entity_node(
                    intended.node_name, group_id=group_id,
                    # NO MERGE ON REPAIR. `merge_duplicates=True` is the
                    # backend default and is licensed for exactly one path —
                    # the episode-write dedup of the PRD's seam S1, which
                    # reaches `_resolve_or_create_entity` directly and never
                    # this method. A repair is not that path: folding two
                    # same-named nodes together is irreversible, and it would
                    # be a SIDE EFFECT of moving an edge rather than a
                    # deliberate act (Ratified Decision 1). The >=2 arm now
                    # raises instead, and is caught immediately below.
                    merge_duplicates=False,
                )
                result = await self._graphiti.reassign_edge(
                    finding.edge_uuid, target_uuid,
                    which_end=finding.which_end, group_id=group_id,
                )
                moved = bool(result.get('moved'))
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except AmbiguousEntityError as exc:
                # A THIRD POSITION, and it must sit AHEAD of the generic
                # `except Exception` below or it never fires. Neither existing
                # disposition describes it:
                #
                # * not `'unrepairable'`-by-NEVER-GUESS — we did not refuse to
                #   guess; zeta determined a target and this pass agreed with
                #   it. What stopped us is a property of the GRAPH, not of the
                #   evidence.
                # * not `'failed'` — the backend did not fail. It did exactly
                #   what it was asked: it REFUSED an irreversible collapse the
                #   repair path is not licensed to trigger. Booking a refusal
                #   as a fault would put it in the same bucket as a FalkorDB
                #   outage, inflate leaf iota's failure rate with an event that
                #   is working as designed, and feed a repair-storm streak
                #   whose whole claim is that something REGRESSED.
                #
                # It lands on `'unrepairable'` because that is what actually
                # happened — the edge is left alone and a human must adjudicate
                # the duplicates — and the `reason` is the field that exists to
                # say WHY. It names the duplicate-name group from the
                # exception's STRUCTURED fields rather than from its message,
                # so nothing here parses a string.
                logger.warning(
                    'Referent repair REFUSED for one edge end: the target name '
                    '%r resolves to %d nodes in %s, and collapsing them is not '
                    'this path to make. The edge is left unrepaired and '
                    'recorded as such: %s',
                    exc.name, len(exc.uuids), group_id, finding.to_dict(),
                )
                repair_stats.repairs.append(ReferentRepair(
                    edge_uuid=finding.edge_uuid,
                    which_end=finding.which_end,
                    outcome=RepairOutcome.UNREPAIRABLE,
                    old_endpoint_uuid=finding.old_endpoint_uuid,
                    check=finding.check,
                    intended_referent=intended.node_name,
                    reason=(
                        f'Repair target {exc.name!r} names a duplicate-name '
                        f'group in {exc.group_id!r}: {list(exc.uuids)!r}. '
                        'Collapsing them is irreversible and is deliberately '
                        'NOT done by the repair path — adjudicate the '
                        'duplicates by hand.'
                    ),
                ))
                continue
            except Exception as exc:
                logger.warning(
                    'Referent repair FAILED for one edge end; it is left '
                    'unrepaired and recorded as such (%s): %s',
                    exc, finding.to_dict(), exc_info=True,
                )
                repair_stats.repairs.append(ReferentRepair(
                    edge_uuid=finding.edge_uuid,
                    which_end=finding.which_end,
                    outcome=RepairOutcome.FAILED,
                    old_endpoint_uuid=finding.old_endpoint_uuid,
                    check=finding.check,
                    intended_referent=intended.node_name,
                    reason=f'{type(exc).__name__}: {exc}',
                ))
                continue

            # STEP 3 SITS OUTSIDE THE WRITE GUARD, in its own, deliberately.
            # By here the endpoint move has ALREADY COMMITTED to the graph, so
            # the two steps' failures mean opposite things and must not share
            # an `except`: a raise from the backstop caught by the write guard
            # above would record `outcome='failed'` with `moved` never set —
            # a committed repair booked as an infrastructure failure that did
            # nothing. That would un-count it in `ReferentRepairStats.repaired`,
            # suppress its streak increment, and drop the
            # emptied node from `_cleanup_emptied_nodes` candidacy: the exact
            # "report zero repairs for an episode that performed one" shape
            # that `_backstop_endpoint_summaries` and the cleanup's own
            # independent guard both already exist to rule out. Same reasoning,
            # same remedy, third site.
            #
            # `_backstop_endpoint_summaries` swallows per node, so only a
            # malformed `result` reaches this arm — and when it does, the
            # fallback reports what `reassign_edge` said IT refreshed, read
            # totally so the recovery path cannot itself raise.
            refreshed: tuple[str, ...] = ()
            if moved:
                try:
                    refreshed = await self._backstop_endpoint_summaries(
                        result, group_id=group_id,
                    )
                except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                    raise
                except Exception:
                    logger.warning(
                        'Referent repair: the backstop summary refresh failed '
                        'wholesale for edge %s; the endpoint move already '
                        'committed and STANDS, and is recorded as a repair. '
                        'Only the summary regeneration is in doubt',
                        finding.edge_uuid, exc_info=True,
                    )
                    reported = (
                        result.get('refreshed_nodes')
                        if isinstance(result, dict) else None
                    )
                    refreshed = (
                        tuple(reported)
                        if isinstance(reported, (list, tuple)) else ()
                    )
            record = ReferentRepair(
                edge_uuid=finding.edge_uuid,
                which_end=finding.which_end,
                outcome=RepairOutcome.REPAIRED,
                # From reassign_edge's topology re-read, NOT from the finding.
                old_endpoint_uuid=result.get(
                    'old_endpoint_uuid', finding.old_endpoint_uuid,
                ),
                check=finding.check,
                new_endpoint_uuid=target_uuid,
                intended_referent=intended.node_name,
                # zeta found no pre-existing node keyed by this name moments
                # earlier under this same lock, so ensure_entity_node minted.
                # A degraded lookup was deferred above and never reaches here,
                # and a duplicate-name group raised AmbiguousEntityError before
                # this record was built, so `None` here means only "absent".
                minted=finding.new_endpoint_uuid is None,
                moved=moved,
                summaries_refreshed=refreshed,
            )
            repair_stats.repairs.append(record)

            if moved:
                # THE CURE, SAID OUT LOUD. Every other disposition on this path
                # already logs — zeta's finding, eta's refusal, its failure,
                # the emptied-node delete — and the endpoint move, the one
                # thing this pass exists to perform, did not. INFO matches that
                # delete line (a strictly more destructive COMPLETED action,
                # already at INFO), and `server/main.py` sets INFO as the
                # deployed root level, so the line genuinely reaches syslog.
                #
                # GATED ON `moved` — the same discriminator
                # `ReferentRepairStats.repaired` counts, because a `moved=False`
                # result is `reassign_edge`'s corroborate-before-acting no-op:
                # the edge was already correct and nothing was written, so
                # there is no executed repair to announce. Sharing the ONE
                # discriminator makes the line count and that property agree by
                # construction rather than by two sites staying in lockstep.
                #
                # The two added keys are the only facts `record` does not hold:
                # eta is told its scope by its CALLER (nine projects interleave
                # in one log), and the old endpoint's NAME lives on the
                # finding. There is deliberately no `new_endpoint_name` —
                # `intended_referent` already IS that node's canonical
                # `node_name`, so a second key would carry one value twice
                # under two names. The payload is built AT the emission because
                # `%s` defers the string rendering, never the `to_dict()` call;
                # no `isEnabledFor` guard, unlike the verify pass's finding log,
                # because that one runs per finding on the DOMINANT shape and
                # this one at most once per executed repair.
                #
                # SETTLED FACTS ONLY, which is why `deleted_emptied_node` is
                # dropped rather than carried. `_cleanup_emptied_nodes` stamps
                # it onto the record by `dataclasses.replace` strictly AFTER
                # this loop, so here it is `''` for EVERY repair — including
                # the ones whose old endpoint is about to be deleted. Reporting
                # it would hand an aggregating consumer a value that is
                # constant by construction and that contradicts the `deleted
                # emptied node` INFO line the cleanup emits moments later. The
                # deletion has its own line; this one says only what is true
                # when it is emitted.
                settled = {
                    key: value
                    for key, value in record.to_dict().items()
                    if key != 'deleted_emptied_node'
                }
                logger.info(
                    'Referent repair executed: %s',
                    {
                        **settled,
                        'group_id': group_id,
                        'old_endpoint_name': finding.old_endpoint_name,
                    },
                )

    async def _backstop_endpoint_summaries(
        self, result: dict[str, Any], *, group_id: str
    ) -> tuple[str, ...]:
        """Step 3 of the repair sequence — a BACKSTOP, not a third unconditional call.

        ``reassign_edge`` already refreshes the two AFFECTED endpoint summaries
        after a real move (the OLD endpoint, which lost the edge, and the NEW
        one, which gained it) — but per-node try/except that LOGS AND SWALLOWS,
        reporting only what actually succeeded in ``refreshed_nodes``. That
        leaves the two naive options both wrong:

        * An unconditional third call DOUBLES the summary regeneration on the
          ~100% happy path, inside the per-group identity lock where every
          extra round-trip serializes same-group writes.
        * Omitting step 3 entirely leaves the PRD's stated user-observable
          signal — "the ``Task N±1`` summary no longer contains it" — silently
          degradable whenever that swallowed exception fires.

        Reading ``refreshed_nodes`` and re-refreshing only the REMAINDER is the
        only formulation that makes the signal a guarantee at zero happy-path
        cost: it is the primitive's own report of what it actually achieved,
        and it is the only way to tell the two apart from out here.

        Per-node try/except that logs and swallows a generic ``Exception``: the
        topology move has ALREADY COMMITTED by the time this runs, so a failed
        summary regeneration must never un-count the repair — that would report
        zero repairs for an episode that performed one, the exact
        silent-degradation shape INV-2 rules out.
        ``CancelledError``/``KeyboardInterrupt``/``SystemExit`` propagate.

        :meth:`GraphitiBackend.set_entity_summary` (task 2057) remains the
        documented MANUAL escape hatch for a stale sentence still carried by a
        genuinely VALID edge, and is deliberately never invoked from here:
        overwriting a summary verbatim is not a decision a write-time pass may
        take unattended.

        Returns:
            The union of what ``reassign_edge`` reported refreshing and what
            this backstop then refreshed — what is true of the GRAPH, not what
            was called.
        """
        already = list(result.get('refreshed_nodes') or ())
        affected = [
            result.get('old_endpoint_uuid'), result.get('new_endpoint_uuid'),
        ]
        refreshed = list(already)
        for node_uuid in affected:
            if not node_uuid or node_uuid in refreshed:
                continue
            try:
                await self._graphiti.refresh_entity_summary(
                    node_uuid, group_id=group_id,
                )
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                logger.warning(
                    'Referent repair: backstop summary refresh failed for node '
                    '%s (edge %s); the endpoint move already committed and '
                    'stands, but that node\'s summary may still name the '
                    'referent the edge no longer hangs off',
                    node_uuid, result.get('uuid'), exc_info=True,
                )
                continue
            refreshed.append(node_uuid)
        return tuple(refreshed)

    async def run(
        self,
        result: Any,
        *,
        group_id: str,
        referents: ReferentSet,
        ambiguous: ReferentSet | None,
        content: str,
        referent_source: str,
    ) -> ReconcileStats:
        """Fold the nine post-write identity/verification/repair sweeps into one call.

        Task 2202 (W6-β): the single reconcile step ``_execute_graphiti_write``
        runs immediately after ``add_episode``, inside α's (task 2198)
        per-group identity lock — making entity identity a write-time
        guarantee instead of a best-effort post-hoc sweep. This obsoletes the
        recurring "duplicate Graphiti node -> manual FalkorDB merge" operator
        runbook (tasks 2073/2081/2110/2118, the /unblock Graphiti-dedup
        protocol): those incidents arose because the sweeps ran outside any
        lock and could race with a concurrent same-group write; folding them
        into one locked reconcile closes that race.

        Runs the first six sub-passes in their pre-existing chain order —
        dependency-restore before sibling-restore, matching the ordering
        this replaces at the ``_execute_graphiti_write`` call site (a
        dependency edge must be un-superseded before the sibling-restore
        pass considers it, so it is correctly skipped there rather than
        double-processed) — and aggregates each sub-pass's int return into
        the matching ``ReconcileStats`` field. ``_invalidate_stale_superseded_
        ttl_edges`` (task 2319) runs immediately after
        ``_restore_falsely_superseded_sibling_edges``, grouping the two
        edge-temporal passes together, and before ``_dedup_episode_nodes``:
        it is the mirror-image, under-invalidation-direction counterpart of
        the sibling-restore pass.

        ``_verify_episode_referents`` (task 3671, PRD leaf zeta) runs LAST,
        after ``_normalize_task_node_names``, and that ordering is load-bearing:
        it keys on the canonical ``Task N`` names the normalization pass
        produces, and the ``new_endpoint_uuid`` it resolves — plus any repair
        leaf eta performs off its findings — must describe POST-normalization
        topology. Minting a ``Task N`` node before normalization ran would
        create exactly the duplicate that pass exists to collapse. (Should task
        3335's cross-project split ever land, zeta must run after that too, for
        the same reason.) It is also the one sub-pass that performs no writes:
        it DETECTS and records, and its ``ReferentStats`` is the structured
        evidence eta acts on.

        ``_repair_episode_referents`` (task 3672, PRD leaf eta) is the EIGHTH
        and last, and the ONLY WRITING CONSUMER of zeta's detect-only output —
        it re-derives no verdict of its own, acting on nothing but the findings
        handed to it. Its placement after zeta is a data dependency (it takes
        zeta's ``ReferentStats`` as its argument), and its placement after
        ``_normalize_task_node_names`` is load-bearing in the SAME direction
        zeta's is, only more so: eta MINTS ``Task N`` nodes and REPOINTS edges
        onto them, so minting before normalization ran would create exactly the
        duplicate-name pair that pass exists to collapse — the repair would
        introduce the disease it was called to cure.

        It runs under ``_execute_graphiti_write``'s ``identity_lock(group_id)``
        hold, and eta performs no locking of its own.

        One repair shape is deliberately NOT automated: a stale sentence still
        carried by a genuinely VALID edge. ``refresh_entity_summary`` regenerates
        a summary from the edges that remain, so it cannot remove a sentence
        whose edge is correct; ``GraphitiBackend.set_entity_summary`` (task 2057)
        stays the documented MANUAL escape hatch for that case. Overwriting a
        summary verbatim is not a decision a write-time pass may take unattended.

        ``_check_dependency_direction`` (task 3770) is the ninth and last. It
        checks the direction of freshly-extracted dependency facts against live
        Taskmaster edges, retiring an edge only when ground truth contradicts
        it and never rewriting a fact. It reads only edge ``.fact`` text, so it
        runs after eta and leaves zeta's and eta's ordering contracts alone.

        Each sub-pass runs under its own best-effort guard: a generic
        ``Exception`` is logged and recorded as that sub-pass's label in
        ``ReconcileStats.errors`` (leaving its count at its default — ``0`` for
        the six int passes, an empty ``ReferentStats`` for zeta, an empty
        ``ReferentRepairStats`` for eta, and an empty list for the
        dependency-direction check), and the remaining sub-passes still
        run — a single sub-pass failure must never fail the already-committed
        episode write. That guarantee is worth most at eta, the one pass that
        WRITES: its failure is the likeliest to be real, and it arrives after
        the episode is already durable.
        ``CancelledError``/``KeyboardInterrupt``/``SystemExit`` are never
        swallowed; they propagate immediately and skip any later sub-passes.

        Args:
            result: The value returned by ``add_episode`` (typically an
                AddEpisodeResults object), forwarded verbatim to every
                sub-pass.
            group_id: The project graph this episode was written to.
            referents: The referent set the write DECLARED itself to be about,
                forwarded to the verification sub-pass. Defaults to empty, which
                makes that pass a no-op — so every caller predating task 3671 is
                unchanged.
            ambiguous: The PRODUCER's ambiguity set, read off the wire and
                forwarded verbatim to the verification sub-pass. ``None`` means
                the row carried no such key, which that pass answers with a
                permissive re-derivation; see it for why the distinction from
                ``()`` is load-bearing.

        Returns:
            A ReconcileStats aggregating every sub-pass's count, the
            verification pass's findings, the repair pass's structured records,
            and any per-sub-pass failure labels.
        """
        if not self._graphiti.identity_lock_held(group_id):
            raise IdentityLockNotHeld(group_id)
        write = EpisodeWriteResult.from_graphiti(result)
        stats = ReconcileStats()
        stats.edges_deduped = await self._run_pass(
            stats, '_dedup_episode_edges',
            self._dedup_episode_edges(write, group_id=group_id), 0,
        )
        stats.dependency_edges_restored = await self._run_pass(
            stats, '_restore_superseded_dependency_edges',
            self._restore_superseded_dependency_edges(write, group_id=group_id), 0,
        )
        stats.sibling_edges_restored = await self._run_pass(
            stats, '_restore_falsely_superseded_sibling_edges',
            self._restore_falsely_superseded_sibling_edges(write, group_id=group_id), 0,
        )
        stats.stale_ttl_edges_invalidated = await self._run_pass(
            stats, '_invalidate_stale_superseded_ttl_edges',
            self._invalidate_stale_superseded_ttl_edges(write, group_id=group_id), 0,
        )
        stats.nodes_resolved = await self._run_pass(
            stats, '_dedup_episode_nodes',
            self._dedup_episode_nodes(write, group_id=group_id), 0,
        )
        stats.task_names_normalized = await self._run_pass(
            stats, '_normalize_task_node_names',
            self._normalize_task_node_names(write, group_id=group_id), 0,
        )
        stats.referent_stats = await self._run_pass(
            stats, '_verify_episode_referents',
            self._verify_episode_referents(
                write, group_id=group_id, referents=referents,
                content=content, referent_source=referent_source,
                ambiguous=ambiguous,
            ),
            ReferentStats(),
        )
        # The repair consumes the verification's findings, so it is built only
        # after they exist; on a failed verification it walks none.
        stats.repair_stats = await self._run_pass(
            stats, '_repair_episode_referents',
            self._repair_episode_referents(
                stats.referent_stats, group_id=group_id,
                episode_uuid=write.episode_uuid or '',
            ),
            ReferentRepairStats(),
        )
        stats.dependency_direction_findings = await self._run_pass(
            stats, '_check_dependency_direction',
            self._check_dependency_direction(write, group_id=group_id), [],
        )
        return stats

    @staticmethod
    async def _run_pass(
        stats: ReconcileStats, label: str, coro: Awaitable[_T], default: _T,
    ) -> _T:
        """Await one pass; on failure log it, record *label* in ``stats.errors`` and return *default*.

        Cancellation, ``KeyboardInterrupt`` and ``SystemExit`` propagate.
        """
        try:
            return await coro
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.exception(
                'Sub-pass %s failed during the episode identity reconcile; '
                'continuing with the remaining sub-passes',
                label,
            )
            stats.errors.append(label)
            return default

    def record_referent_source(self, source: str) -> None:
        """Count one Graphiti write attempt under its referent source."""
        self._referent_source_counts[source] += 1

    @property
    def counts(self) -> IdentityCounts:
        """A frozen snapshot of every counter and the live repair streaks."""
        streaks = self._referent_repair_streaks
        return IdentityCounts(
            referent_sources=MappingProxyType(dict(self._referent_source_counts)),
            findings=MappingProxyType(dict(self._referent_finding_counts)),
            repairs=MappingProxyType(dict(self._referent_repair_counts)),
            repair_streaks=MappingProxyType(
                {group: streaks.count(group) for group in streaks.tracked_keys},
            ),
        )
