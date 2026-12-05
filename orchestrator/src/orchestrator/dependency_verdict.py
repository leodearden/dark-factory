"""The answer to "are this task's dependencies satisfied?" (task 6518).

:func:`deps_verdict` is THE dependency predicate, and it answers in three
states.  Dispatch reads only ``.satisfied``, so an UNKNOWN dependency waits
exactly as an UNSATISFIED one does.  Park GC expires a park only on
UNSATISFIED and keeps it on UNKNOWN: expiry needs affirmative evidence
(esc-6040-7 D2, INV-3 corroborate before acting).

The predicate is pure; escalations and counters belong to its callers in the
scheduler.  Its DEBUG lines explain why dispatch waits, so they log under the
scheduler's logger.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from itertools import islice

from shared.declared_checks import declared_checks
from shared.task_fields import dependency_ids
from shared.task_metadata import parse_metadata

from orchestrator.deploy_state import awaits_scheduled_restart
from orchestrator.task_status import TERMINAL_STATUSES

logger = logging.getLogger('orchestrator.scheduler')


class DepKind(StrEnum):
    """Which dependency arm produced a non-satisfied verdict."""

    LOCAL = 'local'
    EXTERNAL = 'external'
    DELIVERED_CHECK = 'delivered_check'
    SCHEDULED_DEPLOY = 'scheduled_deploy'


class DepState(StrEnum):
    SATISFIED = 'satisfied'
    UNSATISFIED = 'unsatisfied'
    UNKNOWN = 'unknown'


@dataclass(frozen=True)
class DepsVerdict:
    """A dependency answer; ``kind`` names the arm iff the answer is not SATISFIED.

    ``sealed_dependencies`` names the sealed dependencies a start on queued
    work waits on (:meth:`waiting_on`); the answer is otherwise UNSATISFIED/LOCAL.
    """

    state: DepState
    kind: DepKind | None = None
    sealed_dependencies: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if (self.kind is None) != (self.state is DepState.SATISFIED):
            raise ValueError(
                f'a {self.state} dependency verdict cannot carry kind {self.kind}: '
                'a kind names the arm of an unsatisfied or unknown verdict only'
            )
        if self.sealed_dependencies and (
            self.state is not DepState.UNSATISFIED or self.kind is not DepKind.LOCAL
        ):
            raise ValueError(
                f'a {self.state} dependency verdict of kind {self.kind} cannot name '
                f'sealed dependencies {sorted(self.sealed_dependencies)!r}: only an '
                'unsatisfied local verdict names them'
            )

    @classmethod
    def unsatisfied(cls, kind: DepKind) -> DepsVerdict:
        return cls(DepState.UNSATISFIED, kind)

    @classmethod
    def waiting_on(cls, dependencies: frozenset[str]) -> DepsVerdict:
        """The start-on-queued-work answer: unsatisfied on the local arm, waiting on sealed *dependencies*."""
        if not dependencies:
            raise ValueError('a waiting_on verdict names at least one sealed dependency')
        return cls(DepState.UNSATISFIED, DepKind.LOCAL, frozenset(dependencies))

    @classmethod
    def unknown(cls, kind: DepKind) -> DepsVerdict:
        return cls(DepState.UNKNOWN, kind)

    @property
    def satisfied(self) -> bool:
        return self.state is DepState.SATISFIED

    @staticmethod
    def combine(verdicts: Iterable[DepsVerdict]) -> DepsVerdict:
        """The first UNSATISFIED verdict, else the first UNKNOWN, else SATISFIED."""
        first_unknown: DepsVerdict | None = None
        for verdict in verdicts:
            if verdict.state is DepState.UNSATISFIED:
                return verdict
            if verdict.state is DepState.UNKNOWN and first_unknown is None:
                first_unknown = verdict
        return DEPS_SATISFIED if first_unknown is None else first_unknown


DEPS_SATISFIED = DepsVerdict(DepState.SATISFIED)


def task_external_deps(task: dict) -> list[str]:
    """Return *task*'s ``metadata.external_deps`` as canonical wire strings.

    THE single seam every scheduler external_deps read routes through
    (task 2167 — W3-δ SEAM A).  Delegates to the shared, versioned
    ``shared.task_metadata.parse_metadata`` parser instead of the old untyped
    ``(task.get('metadata') or {}).get('external_deps') or []`` idiom, which
    ``AttributeError``s on JSON-string metadata (str has no ``.get``).

    ``direction='read'`` makes this best-effort — it never raises, even on
    corrupt/unparseable metadata — so a bad historical metadata row cannot
    break a scheduler dispatch tick (matches the scheduler's existing
    fail-safe philosophy).

    The return value stays ``list[str]`` — the canonical "project_id:task_id"
    wire form fed to ``get_external_statuses`` / the external-status cache —
    and is intentionally NOT converted to ``list[ExternalDep]`` (PRD Open
    Question #4): a malformed dep must still reach ``get_external_statuses``
    so it can resolve to the ``malformed`` sentinel and escalate, which
    pre-filtering with ``ExternalDep.parse`` would silently prevent.
    """
    metadata, _warnings = parse_metadata(task.get('metadata'), direction='read')
    return metadata.external_deps


def deps_verdict(
    task: dict,
    status_map: dict[str, str],
    tasks_by_id: dict[str, dict] | None = None,
    *,
    external_status_cache: dict[str, str] | None = None,
    external_resolver_failed: bool = False,
    delivered_check_cache: dict[str, bool] | None = None,
    terminal_dep_records: dict[str, dict] | None = None,
    deferred_terminal_deps: Collection[str] = frozenset(),
    sealed_dependencies: Collection[str] = frozenset(),
) -> DepsVerdict:
    """THE dependency predicate: are *task*'s dependencies satisfied?

    Four arms, local then scheduled-deploy then external then delivered-check,
    combined by :meth:`DepsVerdict.combine`: the first arm known UNSATISFIED
    wins, else the first UNKNOWN.  The arms run lazily in that order, so none
    runs, or logs, after an UNSATISFIED one.

    **Local**: a dep is satisfied when its status is in
    :data:`TERMINAL_STATUSES` (``done`` or ``cancelled``).  ``cancelled``
    represents an obsolete or duplicate task and should not block its
    dependents — the dependent re-architects against current main and either
    finds the work already merged or escalates for a different reason.  A dep
    with no *status_map* entry is UNSATISFIED.

    **Intra-train allowance (PRD § 9.3):** when *tasks_by_id* is supplied,
    a dep in status ``merge-deferred`` is also treated as satisfied provided
    that BOTH the dependent (*task*) and the dep carry ``metadata.train.id``
    AND their train IDs match.  This allows the next member of an atomic
    train to dispatch as soon as its predecessor has been parked by the
    merge-deferred gate, without waiting for a full ``done`` transition.
    When *tasks_by_id* is ``None`` (the default), the allowance is disabled
    and ``merge-deferred`` blocks like any other non-terminal status.  The
    allowance also requires the dep record to be present in *tasks_by_id*;
    a missing dep (stale snapshot) is treated conservatively as blocking.

    **Scheduled self-deploy**: a TERMINAL local dep whose
    ``done_provenance.kind`` is ``deterministic-deploy-scheduled`` holds its
    dependent (UNSATISFIED) until its ``deploy_state.phase`` reaches
    ``verified`` or ``done`` — see
    ``orchestrator/src/orchestrator/deploy_state.py::awaits_scheduled_restart``;
    the phase writer is ``orchestrator/src/orchestrator/scheduled_deploy_settle.py``.
    The record is read from *tasks_by_id*, else *terminal_dep_records*.  A
    missing record does not hold, unless the dep is in
    *deferred_terminal_deps*: the per-tick record fetch budget deferred it
    before it was ever cached, so it may be held, and the arm answers UNKNOWN
    until a later tick fetches it.

    **Cross-project external deps**: consulted only when
    *external_status_cache* is not ``None``.  An external dep in
    ``task.metadata.external_deps`` is satisfied iff its cached status is
    exactly ``'done'``; any other reported value, live status or sentinel
    (``unknown_project`` / ``unknown_task`` / ``malformed``), is UNSATISFIED.
    A dep missing from the cache, or any external dep when
    *external_resolver_failed* is ``True``, is UNKNOWN.

    **Delivered checks** (capability-delivered-checks PRD, task delta):
    consulted only when *delivered_check_cache* is not ``None`` AND
    *tasks_by_id* is supplied.  Each TERMINAL (done/cancelled) local dep whose
    record declares any ``metadata.delivered_checks`` must resolve to
    exactly ``True`` in *delivered_check_cache* (keyed by dep task id) — this
    applies to a ``cancelled`` dep just as much as a ``done`` one, since the
    check trusts the state of ``main``, not the status label.  ``False`` (the
    check ran and FAILED) is UNSATISFIED; a dep absent from the cache
    (errored, over budget, or not yet evaluated this tick) is UNKNOWN.  A dep
    whose record carries no ``metadata.delivered_checks`` is never consulted.

    **``terminal_dep_records`` fallback (task 2692, δ/ε follow-up):** the
    active-only ``get_tasks`` fetch that seeds *tasks_by_id* excludes
    DONE/CANCELLED tasks, so a just-completed dep is often genuinely ABSENT
    from *tasks_by_id* even though its TERMINAL status is already in
    *status_map*.  When ``tasks_by_id.get(dep_id)`` misses (``None``) and
    *terminal_dep_records* is not ``None``, the delivered-check and
    scheduled-deploy arms look the dep record up there instead — a purely
    ADDITIVE fallback (never the intra-train merge-deferred allowance above,
    which deals exclusively with non-terminal deps already present in
    *tasks_by_id*).  If the dep is present in *tasks_by_id*,
    *terminal_dep_records* is never consulted (*tasks_by_id* wins).  If the
    dep is absent from BOTH, the arm skips it, except that the scheduled-deploy
    arm waits on a dep in *deferred_terminal_deps* (above).

    **Sealed dependencies** (start on queued work,
    ``plans/start-on-queued-work-prd.md`` section 5.3): an opt-in input, and
    a caller that omits it gets the answers above.  When every unfinished
    local dep is in *sealed_dependencies* and every other arm passes with
    those deps set aside, the answer is :meth:`DepsVerdict.waiting_on` them:
    still UNSATISFIED/LOCAL, so never satisfied, and naming them all.

    Dependency ids are read by ``shared/src/shared/task_fields.py::dependency_ids``.

    Emits a DEBUG log when a dependency blocks dispatch, naming the dep ID
    and its current status to aid diagnosis of premature-dispatch issues.
    Emits a separate DEBUG log when the intra-train allowance fires.
    """
    dep_ids = dependency_ids(task)
    # The one walk of the local deps, so each logs once: the local arm needs
    # the first unfinished dep, the sealed-dependencies answer every one.
    walk = _unfinished_local_deps(task, list(dict.fromkeys(dep_ids)), status_map, tasks_by_id)
    unfinished = list(walk) if sealed_dependencies else list(islice(walk, 1))
    arms = partial(
        _arm_verdicts,
        task=task,
        status_map=status_map,
        tasks_by_id=tasks_by_id,
        external_status_cache=external_status_cache,
        external_resolver_failed=external_resolver_failed,
        delivered_check_cache=delivered_check_cache,
        terminal_dep_records=terminal_dep_records,
        deferred_terminal_deps=deferred_terminal_deps,
    )
    verdict = DepsVerdict.combine(arms(dep_ids, unfinished_local=unfinished))
    if not unfinished or not set(unfinished) <= set(sealed_dependencies):
        return verdict
    set_aside = [dep_id for dep_id in dep_ids if dep_id not in unfinished]
    if DepsVerdict.combine(arms(set_aside, unfinished_local=())).satisfied:
        return DepsVerdict.waiting_on(frozenset(unfinished))
    return verdict


def _arm_verdicts(
    dep_ids: list[str],
    *,
    unfinished_local: Collection[str],
    task: dict,
    status_map: dict[str, str],
    tasks_by_id: dict[str, dict] | None,
    external_status_cache: dict[str, str] | None,
    external_resolver_failed: bool,
    delivered_check_cache: dict[str, bool] | None,
    terminal_dep_records: dict[str, dict] | None,
    deferred_terminal_deps: Collection[str],
) -> Iterator[DepsVerdict]:
    """Each arm's verdict over *dep_ids*, lazily and in order: the one home of :func:`deps_verdict`'s arm list.

    *unfinished_local* is the caller's walk of :func:`_unfinished_local_deps`
    over *dep_ids*; the local arm reads it rather than walking again.
    """
    yield _local_verdict(unfinished_local)
    yield _scheduled_deploy_verdict(
        task, dep_ids, status_map, tasks_by_id, terminal_dep_records, deferred_terminal_deps,
    )
    yield _external_verdict(task, external_status_cache, external_resolver_failed)
    yield _delivered_check_verdict(
        task, dep_ids, status_map, tasks_by_id, delivered_check_cache, terminal_dep_records,
    )


def _local_verdict(unfinished_local: Collection[str]) -> DepsVerdict:
    """The local arm of :func:`deps_verdict`: SATISFIED or UNSATISFIED, never UNKNOWN.

    UNSATISFIED when any dep is unfinished, as :func:`_unfinished_local_deps` decides.
    """
    if not unfinished_local:
        return DEPS_SATISFIED
    return DepsVerdict.unsatisfied(DepKind.LOCAL)


def _unfinished_local_deps(
    task: dict,
    dep_ids: list[str],
    status_map: dict[str, str],
    tasks_by_id: dict[str, dict] | None,
) -> Iterator[str]:
    """Each dep of *dep_ids* that :func:`_is_unfinished` keeps, logging why each dep is or is not."""
    task_id = str(task.get('id', '?'))
    task_train_id = _train_id(task)
    for dep_id in dep_ids:
        dep_status = status_map.get(dep_id, 'unknown')
        if not _is_unfinished(dep_id, task_train_id, status_map, tasks_by_id):
            if dep_status not in TERMINAL_STATUSES:
                logger.debug(
                    'Task %s: intra-train dep satisfied: dep=%s train_id=%s',
                    task_id,
                    dep_id,
                    task_train_id,
                )
            continue
        logger.debug(
            'Task %s blocked: dep %s has status %s, '
            'need done or cancelled',
            task_id,
            dep_id,
            dep_status,
        )
        yield dep_id


def _train_id(record: Mapping) -> str | None:
    """*record*'s ``metadata.train.id``; an empty id is None, so '' never matches another ''."""
    train = (record.get('metadata') or {}).get('train')
    return train.get('id') or None if isinstance(train, dict) else None


def _is_unfinished(
    dep_id: str,
    dependent_train_id: str | None,
    status_map: Mapping[str, str],
    tasks_by_id: Mapping[str, dict] | None,
) -> bool:
    """Whether *dep_id* still holds its dependent: not terminal and not a same-train merge-deferred dep.

    A dep with no status is unfinished; the intra-train allowance needs the
    dep's record in *tasks_by_id*, and a missing record keeps it unfinished.
    """
    dep_status = status_map.get(dep_id, 'unknown')
    if dep_status in TERMINAL_STATUSES:
        return False
    if dep_status != 'merge-deferred' or dependent_train_id is None or tasks_by_id is None:
        return True
    dep_task = tasks_by_id.get(dep_id)
    return dep_task is None or _train_id(dep_task) != dependent_train_id


@dataclass(frozen=True)
class UnfinishedDependencyGraph:
    """Each task's unfinished local dependencies, read from one pass's task records.

    :meth:`depends_on` follows them through any number of steps
    (``plans/start-on-queued-work-prd.md`` section 5.1).  A task whose record
    is absent has no known dependencies, which only ever answers False.
    """

    unfinished_deps: Mapping[str, frozenset[str]]
    _reachable: dict[str, frozenset[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    @classmethod
    def of(
        cls, tasks_by_id: Mapping[str, dict], status_map: Mapping[str, str],
    ) -> UnfinishedDependencyGraph:
        return cls({
            str(task_id): frozenset(
                dep_id
                for dep_id in dependency_ids(record)
                if _is_unfinished(dep_id, _train_id(record), status_map, tasks_by_id)
            )
            for task_id, record in tasks_by_id.items()
        })

    @classmethod
    def empty(cls) -> UnfinishedDependencyGraph:
        return cls({})

    def depends_on(self, dependent: str, dependency: str) -> bool:
        return dependency in self._reachable_from(dependent)

    def _reachable_from(self, dependent: str) -> frozenset[str]:
        reachable = self._reachable.get(dependent)
        if reachable is None:
            seen: set[str] = set()
            frontier = deque(self.unfinished_deps.get(dependent, ()))
            while frontier:
                dep_id = frontier.popleft()
                if dep_id not in seen:
                    seen.add(dep_id)
                    frontier.extend(self.unfinished_deps.get(dep_id, ()))
            reachable = self._reachable[dependent] = frozenset(seen)
        return reachable


def _dep_record(
    dep_id: str,
    tasks_by_id: dict[str, dict] | None,
    terminal_dep_records: dict[str, dict] | None,
) -> dict | None:
    """*dep_id*'s record: *tasks_by_id* wins, *terminal_dep_records* is the fallback.

    The active-only fetch that seeds *tasks_by_id* excludes a TERMINAL dep,
    so its record usually arrives only through the per-tick backfill
    (``scheduler.py::Scheduler._phase_backfill_terminal_dep_records``).
    """
    record = tasks_by_id.get(dep_id) if tasks_by_id is not None else None
    if record is None and terminal_dep_records is not None:
        record = terminal_dep_records.get(dep_id)
    return record


def _scheduled_deploy_verdict(
    task: dict,
    dep_ids: list[str],
    status_map: dict[str, str],
    tasks_by_id: dict[str, dict] | None,
    terminal_dep_records: dict[str, dict] | None,
    deferred_terminal_deps: Collection[str],
) -> DepsVerdict:
    """The scheduled-deploy arm of :func:`deps_verdict`."""
    verdict = DEPS_SATISFIED
    for dep_id in dep_ids:
        if status_map.get(dep_id, 'unknown') not in TERMINAL_STATUSES:
            continue
        dep_task = _dep_record(dep_id, tasks_by_id, terminal_dep_records)
        if dep_task is None:
            if dep_id in deferred_terminal_deps:
                logger.debug(
                    'Task %s waits: dep %s record not fetched yet (deferred by the '
                    'per-tick fetch budget), so its scheduled-deploy hold is unknown',
                    task.get('id', '?'), dep_id,
                )
                verdict = DepsVerdict.unknown(DepKind.SCHEDULED_DEPLOY)
            # Otherwise fail-open, as in the delivered-check arm below.
            continue
        metadata = dep_task.get('metadata')
        if not isinstance(metadata, dict) or not awaits_scheduled_restart(metadata):
            continue
        deploy_slice = metadata.get('deploy_state')
        logger.debug(
            'Task %s held: dep %s is a scheduled self-deploy whose restart is '
            'not yet verified (deploy_state.phase=%r)',
            task.get('id', '?'),
            dep_id,
            deploy_slice.get('phase') if isinstance(deploy_slice, dict) else deploy_slice,
        )
        return DepsVerdict.unsatisfied(DepKind.SCHEDULED_DEPLOY)
    return verdict


def _external_verdict(
    task: dict,
    external_status_cache: dict[str, str] | None,
    external_resolver_failed: bool,
) -> DepsVerdict:
    """The cross-project arm of :func:`deps_verdict`; inactive without a cache."""
    if external_status_cache is None:
        return DEPS_SATISFIED
    task_id = str(task.get('id', '?'))
    verdict = DEPS_SATISFIED
    for ext_dep in task_external_deps(task):
        if external_resolver_failed:
            logger.debug(
                'Task %s blocked: external dep %r not checked '
                '(resolver failed — fail-safe wait)',
                task_id,
                ext_dep,
            )
            return DepsVerdict.unknown(DepKind.EXTERNAL)
        ext_status = external_status_cache.get(ext_dep)
        if ext_status == 'done':
            continue
        logger.debug(
            'Task %s blocked: external dep %r has status %r, '
            'need done',
            task_id,
            ext_dep,
            ext_status,
        )
        if ext_dep in external_status_cache:
            return DepsVerdict.unsatisfied(DepKind.EXTERNAL)
        verdict = DepsVerdict.unknown(DepKind.EXTERNAL)
    return verdict


def _delivered_check_verdict(
    task: dict,
    dep_ids: list[str],
    status_map: dict[str, str],
    tasks_by_id: dict[str, dict] | None,
    delivered_check_cache: dict[str, bool] | None,
    terminal_dep_records: dict[str, dict] | None,
) -> DepsVerdict:
    """The delivered-check arm of :func:`deps_verdict`; inactive without a cache or *tasks_by_id*."""
    if delivered_check_cache is None or tasks_by_id is None:
        return DEPS_SATISFIED
    task_id = str(task.get('id', '?'))
    verdict = DEPS_SATISFIED
    for dep_id in dep_ids:
        if status_map.get(dep_id, 'unknown') not in TERMINAL_STATUSES:
            continue
        dep_task = _dep_record(dep_id, tasks_by_id, terminal_dep_records)
        if dep_task is None:
            # Conscious fail-OPEN, not a gap: see the identical skip site in
            # scheduler.py::Scheduler._compute_delivered_check_cache (task
            # 2692, reviewer_comprehensive robustness amendment) for the full
            # rationale. In short — an unreadable record (fetch failed in
            # scheduler.py::Scheduler._phase_backfill_terminal_dep_records,
            # which logs a bounded WARNING for it) means this dep is simply
            # never gated here, rather than fail-safe-blocking a dependent
            # whose dep record may never be fetchable.
            continue
        if declared_checks(dep_task.get('metadata')).is_empty:
            continue
        confirmed = delivered_check_cache.get(dep_id)
        if confirmed is True:
            continue
        logger.debug(
            'Task %s blocked: dep %s delivered_checks not confirmed on '
            'main (cache=%r)',
            task_id,
            dep_id,
            confirmed,
        )
        if confirmed is False:
            return DepsVerdict.unsatisfied(DepKind.DELIVERED_CHECK)
        verdict = DepsVerdict.unknown(DepKind.DELIVERED_CHECK)
    return verdict
