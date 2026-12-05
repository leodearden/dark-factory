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


# The canonical relational verb for dependency facts, as in
# routing/classifier.py::_CATEGORY_PATTERNS.
_DEPENDENCY_FACT_RE = re.compile(r'\bdepends on\b', re.I)


def is_dependency_fact(fact: str | None) -> bool:
    """Return True when *fact* says ``depends on`` (case-insensitive, whole words)."""
    return bool(fact) and _DEPENDENCY_FACT_RE.search(fact) is not None  # type: ignore[arg-type]


# A priority override has several sub-attributes (boost_tier, pinned,
# reserve_now, TTL) that coexist as distinct valid edges on one subject, so the
# "priority override" phrase alone does not name a single-valued predicate.
# Each scalar matcher therefore requires the phrase AND its own token, in
# either order. The separators accept runs of hyphens and any whitespace,
# newlines included, because the facts are LLM-generated text.
_PRIORITY_OVERRIDE_TTL_FACT_RE = re.compile(
    r'\bpriority[-\s]+override\b.*\bTTL\b|\bTTL\b.*\bpriority[-\s]+override\b',
    re.I | re.S,
)
# reserve_now also accepts an underscore separator.
_PRIORITY_OVERRIDE_RESERVE_NOW_FACT_RE = re.compile(
    r'\bpriority[-\s]+override\b.*\breserve[-\s_]+now\b'
    r'|\breserve[-\s_]+now\b.*\bpriority[-\s]+override\b',
    re.I | re.S,
)


def is_priority_override_ttl_fact(fact: str | None) -> bool:
    """Return True when *fact* states a priority-override TTL value."""
    return (
        bool(fact) and _PRIORITY_OVERRIDE_TTL_FACT_RE.search(fact) is not None  # type: ignore[arg-type]
    )


def is_priority_override_reserve_now_fact(fact: str | None) -> bool:
    """Return True when *fact* states a priority-override reserve_now value."""
    return (
        bool(fact)
        and _PRIORITY_OVERRIDE_RESERVE_NOW_FACT_RE.search(fact) is not None  # type: ignore[arg-type]
    )


def is_priority_override_scalar_fact(fact: str | None) -> bool:
    """Return True when *fact* states any single-valued priority-override scalar.

    This union cannot tell TTL from reserve_now, so it must not decide which
    edge a fresh fact supersedes; ``priority_override_scalar_predicates`` does.
    """
    return is_priority_override_ttl_fact(fact) or is_priority_override_reserve_now_fact(fact)


_PRIORITY_OVERRIDE_SCALAR_PREDICATES: tuple[tuple[str, Any], ...] = (
    ('ttl', is_priority_override_ttl_fact),
    ('reserve_now', is_priority_override_reserve_now_fact),
)


def priority_override_scalar_predicates(fact: str | None) -> frozenset[str]:
    """Return the scalar classes *fact* states, a subset of ``{'ttl', 'reserve_now'}``.

    A set rather than one name, so a fact naming both scalars keeps both.
    """
    if not fact:
        return frozenset()
    return frozenset(
        name for name, matcher in _PRIORITY_OVERRIDE_SCALAR_PREDICATES if matcher(fact)
    )


@dataclass
class ReconcileStats:
    """What one ``EpisodeIdentityReconciler.run`` did, pass by pass.

    Each int field is the count its pass returned. All zeros with no
    ``errors`` means the episode was already converged.
    """

    edges_deduped: int = 0
    dependency_edges_restored: int = 0
    sibling_edges_restored: int = 0
    stale_ttl_edges_invalidated: int = 0
    nodes_resolved: int = 0
    task_names_normalized: int = 0
    #: The verification pass's findings: which edge, which end, which check,
    #: and what it should have pointed at.
    referent_stats: ReferentStats = field(default_factory=lambda: ReferentStats())
    #: What the repair pass did about each finding, refusals included.
    repair_stats: ReferentRepairStats = field(
        default_factory=lambda: ReferentRepairStats()
    )
    #: One record per dependency-direction finding; a record whose
    #: ``contradicts_ground_truth`` is true names an edge that was retired.
    dependency_direction_findings: list[dict] = field(default_factory=list)
    #: The label of every pass that raised; its field keeps its default.
    errors: list[str] = field(default_factory=list)

    @property
    def dependency_direction_flagged(self) -> int:
        """The number of dependency-direction findings reported this run."""
        return len(self.dependency_direction_findings)


class RepairOutcome(StrEnum):
    """What the repair pass did about one finding."""

    #: ensure_entity_node then reassign_edge ran. ``moved=False`` here is
    #: reassign_edge's no-op on an edge that was already correct.
    REPAIRED = 'repaired'
    #: Left alone on purpose, nothing written. ``reason`` says which refusal:
    #: no determinable target, an implausible whole-set-fallback target, or a
    #: target name shared by several nodes (``AmbiguousEntityError``).
    UNREPAIRABLE = 'unrepairable'
    #: Both ends of one edge would land on one node, so the edge was skipped whole.
    DEGENERATE = 'degenerate'
    #: Nothing written because the backend did not cooperate: a write raised,
    #: or the target lookup was degraded so existence was unknown. An
    #: infrastructure signal, kept apart from the refusals.
    FAILED = 'failed'


#: Consecutive repairing episodes, per group, before the storm alarm fires.
#: Why ten: plans/review-all-s26-memory-service-write-path-and-graph-client-prd.md
#: §Rationale rehomed.
REFERENT_REPAIR_STREAK_THRESHOLD: int = 10


@dataclass(frozen=True, kw_only=True)
class ReferentRepair:
    """What the repair pass did about one :class:`ReferentFinding`, refusals included.

    Frozen with a tuple collection, so a consumer cannot rewrite the evidence;
    the emptied-node stamp is applied with :func:`dataclasses.replace`.
    """

    edge_uuid: str
    #: ``'source'`` or ``'target'``; with :attr:`edge_uuid`, the finding answered.
    which_end: str
    #: A bare string is coerced, and an unregistered one refused.
    outcome: RepairOutcome
    #: The node the end hung off, as ``reassign_edge`` re-read it when it ran.
    old_endpoint_uuid: str
    #: The verification check that produced the finding.
    check: str
    #: The node the end now points at; ``''`` unless repaired.
    new_endpoint_uuid: str = ''
    #: The target's canonical ``node_name``; ``''`` when no target was determined.
    intended_referent: str = ''
    #: Whether ``ensure_entity_node`` minted the target rather than resolving it.
    minted: bool = False
    #: Whether ``reassign_edge`` actually moved the endpoint.
    moved: bool = False
    #: Nodes whose summary reflects the repaired edge set: what
    #: ``reassign_edge`` refreshed plus what the backstop refreshed after it.
    summaries_refreshed: tuple[str, ...] = ()
    #: The emptied node the cleanup deleted, else ``''``.
    deleted_emptied_node: str = ''
    #: Why nothing was repaired: the finding's own reason (no target), the
    #: implausibility sentence, the duplicate-name refusal, the exception text,
    #: or the degraded-lookup deferral.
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
        """A JSON-safe dict keyed by field name; the tuple renders as a list."""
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
    """One repair pass's records; every count is derived from them, never stored."""

    repairs: list[ReferentRepair] = field(default_factory=list)

    @property
    def repaired(self) -> int:
        """Endpoints actually moved (``moved=True``), so an already-correct edge is not counted."""
        return sum(
            1 for r in self.repairs if r.outcome == RepairOutcome.REPAIRED and r.moved
        )

    @property
    def flagged_unrepairable(self) -> int:
        """Records left alone on purpose: unrepairable plus degenerate, never failed."""
        return sum(
            1 for r in self.repairs
            if r.outcome in (RepairOutcome.UNREPAIRABLE, RepairOutcome.DEGENERATE)
        )

    @property
    def degenerate_edges(self) -> int:
        """Edges skipped whole; a degenerate edge has one record per end."""
        return len({r.edge_uuid for r in self.repairs if r.outcome == RepairOutcome.DEGENERATE})

    @property
    def failed(self) -> int:
        """Records the backend thwarted; nothing was written for them."""
        return sum(1 for r in self.repairs if r.outcome == RepairOutcome.FAILED)

    @property
    def nodes_minted(self) -> int:
        """Repair targets ``ensure_entity_node`` created."""
        return sum(1 for r in self.repairs if r.minted)

    @property
    def nodes_deleted(self) -> int:
        """Distinct emptied nodes deleted; one deletion may be stamped on several records."""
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
    """A read-only snapshot of the reconciler's counters.

    The first three are monotonic process-lifetime totals a reader samples and
    differences; every bucket exists from construction.
    """

    #: Graphiti write ATTEMPTS per referent source, counted before add_episode,
    #: so a retried or dead-lettered item counts once per attempt and the
    #: counter stays live through a backend outage. Read it as a rate.
    referent_sources: Mapping[str, int]
    #: Verification findings per check, which partition the findings, and per
    #: finding axis, counted alongside the check, so the buckets do not sum.
    findings: Mapping[str, int]
    #: Repair totals: repaired, flagged_unrepairable, failed, nodes_minted, nodes_deleted.
    repairs: Mapping[str, int]
    #: The live per-group consecutive-repair streak, a gauge rather than a total.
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
        """Lowercase *text* and collapse its whitespace, as graphiti_core does.

        Two facts that differ only in case or spacing compare equal.
        """
        return re.sub(r'\s+', ' ', text.lower()).strip()

    async def _dedup_episode_edges(self, write: EpisodeWriteResult, *, group_id: str) -> int:
        """Delete all but the first of the write's edges sharing one fact between one node pair.

        Edges are grouped by (source node, target node, normalized fact).
        Returns the number of edges ``bulk_remove_edges`` removed.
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
        """Collapse exact-name duplicates of every entity name the write touched.

        graphiti_core resolves an extracted node only against hybrid-search
        candidates, so it can mint a second node under a name that already
        exists. Each distinct name goes through
        ``GraphitiBackend._resolve_or_create_entity``, which resolves a lone
        match, no-ops on none and merges two or more into one survivor.

        A name whose resolve raises is logged and skipped; the next episode
        touching it heals it. Returns the number of names that resolved to a
        node, which counts resolves, not merges.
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
        """Clear ``invalid_at`` on every invalidated dependency-fact edge the write touched.

        Dependencies are additive, so graphiti_core's edge resolution never
        supersedes one legitimately; a real removal goes through
        ``remove_dependency`` instead. An edge whose restore raises is logged
        and skipped. Returns the number of edges restored.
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
        """Clear ``invalid_at`` on invalidated edges whose node pair no valid edge in the write restates.

        A legitimate supersession replaces a fact between two nodes with a
        newer fact between the same two, so an invalidated edge whose
        (source, target) pair no surviving edge of this write restates was
        superseded only for sharing a node with the new fact. An invalidated
        edge whose pair IS restated may be a real contradiction and is left
        alone. Dependency-fact edges are skipped: the dependency restore pass
        owns them. An edge whose restore raises is logged and skipped.
        Returns the number of edges restored.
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
        """Invalidate valid priority-override scalar edges that a fresh edge of the write supersedes.

        A fresh edge is a valid edge of the write that states a TTL or
        reserve_now scalar (``priority_override_scalar_predicates``). For each
        fresh edge's subject (source) node, every other valid edge on that node
        stating one of the same scalar classes is invalidated, so the newest
        write is the only valid edge of its (subject, scalar) shape. A
        candidate of a different class is left alone: TTL and reserve_now
        coexist on one subject.

        Only the subject is queried. ``get_valid_edges_for_node`` is
        undirected, and the target of a scalar fact is a value node shared by
        every subject that ever stated that scalar, so querying it would
        reach other subjects' edges.

        Each stale edge is stamped with the newest ``valid_at`` among its own
        subject's fresh edges, else now (UTC), and invalidated at most once.
        A write with no fresh edge issues no query. An edge whose
        invalidation raises is logged and skipped. Returns the number of edges
        invalidated.
        """
        edges = write.edges
        if not edges:
            return 0

        keep_uuids: set[str] = set()
        subject_node_uuids: set[str] = set()
        subject_predicates: dict[str, set[str]] = {}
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
            return 0

        invalidated = 0
        failed = 0
        processed_uuids: set[str] = set()
        for node_uuid in subject_node_uuids:
            candidates = await self._graphiti.get_valid_edges_for_node(
                node_uuid, group_id=group_id,
            )
            stamp = subject_stamps.get(node_uuid) or datetime.now(UTC)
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

        The classification rules live in
        ``middleware/dependency_direction_check.py``.

        - An episode with no dependency fact returns ``[]`` without reading
          Taskmaster.
        - The project root is the group's entry in the known projects, with no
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
        """Collapse every spelling of each touched task's node onto one node named 'Task N'.

        Extraction mints task nodes under whatever spelling the text used
        ('task 132', 'tasks 153', 'task #1153'), so one task can split into a
        family of nodes. For each distinct task the write's nodes name, even
        when the write itself used the canonical spelling, one
        ``find_entity_nodes_by_name_substring`` probe on the number fetches
        candidates and ``group_task_node_families`` keeps the family members
        (why the rule is applied here and not in Cypher:
        ``plans/review-all-s26-memory-service-write-path-and-graph-client-prd.md``
        §Rationale rehomed).

        The family's first member in the backend's survivor-first order
        (highest provenance rank, then oldest, then uuid) survives. Every
        other member is merged into it, and only then is it renamed to the
        canonical name, so a failure part way never leaves two nodes named
        'Task N'. A family whose repair raises is logged and skipped. Returns
        the number of merges plus renames.
        """
        nodes = write.nodes
        if not nodes:
            return 0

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
        """Repair the edge ends verification found on the wrong node; return one record per finding.

        Findings are grouped by edge. An edge whose findings would put both
        ends on one node is skipped whole; every other edge goes through
        :meth:`_repair_edge_findings`, which lists the guards that leave a
        finding alone. Then the nodes the repairs emptied are cleaned up, the
        group's streak is recorded, and the storm alarm fires at the threshold.

        The uuid handed to ``reassign_edge`` is always ``ensure_entity_node``'s
        return, never the finding's ``new_endpoint_uuid``: it re-reads under
        the lock, mints an absent target and, with ``merge_duplicates=False``,
        refuses a target name several nodes share. ``reassign_edge`` re-reads
        both endpoints and no-ops on an already-correct edge, so a record's old
        endpoint is the one it reports.

        *episode_uuid* is used only by the cleanup's foreign-relationship
        check; ``''`` excludes nothing, which is the fail-closed value.
        """
        repair_stats = ReferentRepairStats()

        # Grouped by edge FIRST, so the degenerate predicate is evaluated once
        # per edge BEFORE any backend call for that edge. dict preserves
        # insertion order, so findings are still processed in verification's order.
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
        """Add one pass to the repair totals and update the group's streak.

        The totals always accumulate. The streak counts consecutive episodes
        that moved an endpoint, by one per episode however many moved:

        * at least one endpoint moved: the streak grows by one;
        * nothing moved but a repair failed: unchanged, and no key is created,
          since a backend fault is evidence neither of a storm nor of health;
        * nothing moved and verification checked an endpoint: the run ends,
          the positive health signal;
        * nothing moved and nothing was checked: unchanged, no key created.

        Only a pass that looked and found nothing ends a run, so the common
        episode that checks nothing cannot keep the alarm from ever reaching
        the threshold.

        Returns the streak after an increment, else ``None``. The gate
        thresholds this value rather than re-reading the streak, so a pass that
        merely leaves a breached streak in place never re-pages.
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
        """File the repair-storm alarm for *group_id*; never raises a generic exception.

        It runs on every breach (``streak >= threshold``); folding a sustained
        storm into one operator entry is the escalator's dedupe. The project
        root is the group's entry in the known projects with no fallback: a
        missing root is logged as a refusal rather than filed into the server's
        working directory. The filing is blocking filesystem I/O, so it runs
        through ``asyncio.to_thread`` and is awaited, with the identity lock
        still held. A filing failure is logged and swallowed, since the
        repairs it reports have already committed; cancellation propagates.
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
        """Delete the nodes this pass emptied, when all four conditions hold.

        It runs after every reassignment of the episode, and checks in this
        order, cheapest first:

        1. A record moved an endpoint off the node (``repaired`` with
           ``moved=True``). The node that gained the edge is never a candidate.
        2. The name the finding reported parses as a canonical task label
           (``parse_node_name``, which is anchored, so 'Task 42 orchestrator'
           survives). A node with no known name is skipped.
        3. ``get_valid_edges_for_node`` returns nothing.
        4. ``count_foreign_relationships`` returns 0: nothing but this
           episode's own MENTIONS is attached, invalidated RELATES_TO history
           included.

        Condition 3 sees only valid RELATES_TO, while the delete is a DETACH
        DELETE, so a project-owned 'Task N' whose edges the stale-TTL pass just
        invalidated would otherwise lose its history. ``delete_entity(force=False)``
        re-runs condition 3's query, which only guards the race where the node
        gains a valid edge before the delete. Both imprecisions of condition 4
        (a self-loop counts twice; ``episode_uuid=''`` excludes nothing) only
        ever refuse a delete; if it refuses unexpectedly, investigate the node
        rather than relaxing the check.

        A deletion is stamped onto the matching records with
        :func:`dataclasses.replace`. A candidate whose check or delete raises
        is logged and skipped; cancellation propagates.
        """
        candidates: list[str] = []
        for record in repair_stats.repairs:
            if record.outcome != RepairOutcome.REPAIRED or not record.moved:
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
        """Would repairing this edge's findings leave both ends on one node?

        True when two findings share an old endpoint (a self-loop on the wrong
        node), or two resolvable findings target the same rendered
        ``node_name``, which is what ``ensure_entity_node`` keys on (two
        Referents differing only in ``kind`` render the same name). Decided
        before any write, because ``reassign_edge``'s self-loop refusal would
        arrive after the first end had already moved.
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
        """Repair one non-degenerate edge's findings, recording each.

        Four dispositions leave a finding unwritten, checked in this order:

        1. No target was determined: ``unrepairable`` with verification's reason.
        2. The target lookup was degraded: ``failed``, deferred.
        3. A whole-set-fallback target that is not plausible
           (``_implausible_target_reason``): ``unrepairable``, never minted.
        4. ``ensure_entity_node`` raises ``AmbiguousEntityError`` because the
           target name is shared: ``unrepairable``.

        Otherwise ``ensure_entity_node`` then ``reassign_edge`` run under one
        guard, whose other failures record ``failed``. After a committed move
        the summary backstop runs under a separate guard, so its failure can
        never turn a real repair into ``failed``.
        """
        for finding in findings:
            intended = finding.intended_referent
            if not finding.resolvable or intended is None:
                # NEVER GUESS: no target was determined, so the finding is recorded
                # with verification's own reason, verbatim, and left alone.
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
                # The target lookup was degraded, so whether the node exists is
                # unknown: deferred as 'failed' rather than resolved or minted.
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
                # A whole-set-fallback target (the fact does not cite it) must be
                # plausible before ensure_entity_node can mint it. Existence is read
                # from verification's lookup, made under this same lock; a stale None
                # can only refuse.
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

            # Per-finding containment: each finding names a distinct edge end, so
            # one failure must not abort the rest.
            try:
                target_uuid = await self._graphiti.ensure_entity_node(
                    intended.node_name, group_id=group_id,
                    # Never merge as a side effect of moving an edge; a shared name
                    # raises AmbiguousEntityError instead.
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
                # Ahead of the generic arm: a duplicate-name refusal is the graph
                # needing a human, not a backend fault, so it is 'unrepairable' with
                # the group named from the exception's structured fields.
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

            # The move has committed, so a backstop failure must not book it as
            # 'failed'. Only a malformed result reaches this arm; the fallback
            # reports what reassign_edge said it refreshed, read so it cannot raise.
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
                # Verification found no node of this name under this same lock, and a
                # degraded lookup or a shared name never reaches here, so None means
                # the target was minted.
                minted=finding.new_endpoint_uuid is None,
                moved=moved,
                summaries_refreshed=refreshed,
            )
            repair_stats.repairs.append(record)

            if moved:
                # One INFO line per executed repair, gated on `moved` as
                # ReferentRepairStats.repaired is, so the two counts agree. It adds
                # only the group and the old endpoint's name to the record, and omits
                # deleted_emptied_node, which the cleanup stamps after this loop.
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
        """Refresh whichever affected endpoint summary ``reassign_edge`` did not report refreshing.

        ``reassign_edge`` refreshes both affected endpoints itself but swallows
        a per-node failure, reporting only successes in ``refreshed_nodes``.
        Refreshing just the remainder keeps the old endpoint's summary from
        still naming a referent it no longer carries, at no cost when nothing
        failed. A failed refresh here is logged and skipped, since the move has
        committed; cancellation propagates. A stale sentence carried by a
        VALID edge is not repaired here (why:
        ``plans/review-all-s26-memory-service-write-path-and-graph-client-prd.md``
        §Rationale rehomed).

        Returns what is now refreshed: the reported nodes plus this backstop's.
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
        """Run the nine identity passes over one ``add_episode`` *result*, in body order.

        The caller must hold ``graphiti.identity_lock(group_id)``; otherwise
        this raises ``IdentityLockNotHeld`` before touching the backend.
        *result* is read once through ``EpisodeWriteResult.from_graphiti``.

        The passes run in the order the body awaits them: the four edge
        passes, node dedup, task-name normalisation, referent verification,
        the repair of what verification found, and the dependency-direction
        check. Why that order:
        ``plans/review-all-s26-memory-service-write-path-and-graph-client-prd.md``
        §Rationale rehomed.

        A pass that raises is logged, its label is appended to
        ``ReconcileStats.errors``, its field keeps its default, and the later
        passes still run. Cancellation, ``KeyboardInterrupt`` and
        ``SystemExit`` propagate at once.

        *referents* is the set the write declared itself to be about; empty
        makes verification a no-op. *ambiguous* is the producer's ambiguity
        set; ``None`` (a row without one) makes verification re-derive it
        from *content*.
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
        """Count one Graphiti write attempt under its referent source; call it before ``add_episode``."""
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
