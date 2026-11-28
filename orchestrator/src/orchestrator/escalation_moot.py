"""Decide, from evidence, whether an open escalation is moot.

A record is moot when the thing it holds open no longer needs a decision: its
subject task finished, was cancelled, or landed on main.  Which of those
states moots a record depends on the record's class, and the one table naming
that is :data:`MOOTING_STATES`.

Pure: no I/O, no queue, no scheduler.  The evidence is gathered and the
verdicts applied by ``orchestrator/src/orchestrator/escalation_moot_sweep.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from escalation.classify import (
    DONE_STEP_COMMIT_SUGGESTED_ACTION,
    SCOPE_DIVERGENCE_SUGGESTED_ACTION,
    SeatTier,
    classify_resolver_tier,
    is_harness_filed,
)
from escalation.declared_pins import blocking_pin_declarations
from escalation.models import Escalation, cascade_parent_id
from shared.task_statuses import TaskStatus


class SubjectState(StrEnum):
    """What the subject task's evidence says about it."""

    DONE_MERGED = 'done-merged'
    DONE = 'done'
    CANCELLED = 'cancelled'
    LANDED = 'landed'
    LIVE = 'live'
    UNKNOWN = 'unknown'


# Task 2725's Leo-ratified list of done_provenance kinds whose content is
# confirmed merged. It EXCLUDES 'found_on_main' (a done task whose content may
# not have landed; it has its own landing guards), 'dispatch-gate-already-on-main'
# (not in the ratified list) and the commitless kinds, which never had a step
# commit to orphan.
MERGED_DONE_PROVENANCE_KINDS: frozenset[str] = frozenset({
    'merged',
    'dispatch-gate-marker-found',
    'dispatch-gate-content-equivalent',
})

# A merge marker counts as landing evidence only while the task is still being
# carried to done. On a pending or deferred task it may be a stale marker left
# by an earlier incarnation of a re-opened task.
_LANDABLE_STATUSES: frozenset[TaskStatus] = frozenset({
    TaskStatus.IN_PROGRESS, TaskStatus.BLOCKED,
})


def needs_landing_evidence(status: str | None) -> bool:
    """Can branch landing evidence change the state of a subject in *status*?

    The sweep reads a merge marker only when this holds, and
    :func:`subject_state` derives LANDED only when it holds, so the read and
    the derivation cannot drift apart.
    """
    return status in _LANDABLE_STATUSES


def _merged_provenance(task: Mapping[str, Any] | None) -> bool:
    metadata = task.get('metadata') if task is not None else None
    provenance = metadata.get('done_provenance') if isinstance(metadata, dict) else None
    return isinstance(provenance, dict) and provenance.get('kind') in MERGED_DONE_PROVENANCE_KINDS


def subject_state(
    status: str | None, task: Mapping[str, Any] | None, *, landed: bool = False,
) -> SubjectState:
    """Classify a subject task from its *status*, its *task* row and branch landing evidence.

    *landed* is whether the task's branch carries a merge marker on main and
    no live workflow is still finishing it.  An absent or unrecognised status
    is UNKNOWN, never a terminal state.
    """
    if status not in TaskStatus.__members__.values():
        return SubjectState.UNKNOWN
    if status == TaskStatus.DONE:
        return SubjectState.DONE_MERGED if _merged_provenance(task) else SubjectState.DONE
    if status == TaskStatus.CANCELLED:
        return SubjectState.CANCELLED
    if landed and needs_landing_evidence(status):
        return SubjectState.LANDED
    return SubjectState.LIVE


class MootClass(StrEnum):
    """Which mooting rule a record answers to, in precedence order."""

    LANDING_KEYED = 'landing-keyed'
    ALLOWLISTED = 'allowlisted'
    INFO = 'info'
    UNCOVERED = 'uncovered'


_LANDING_ACTIONS: frozenset[str] = frozenset({
    DONE_STEP_COMMIT_SUGGESTED_ACTION, SCOPE_DIVERGENCE_SUGGESTED_ACTION,
})


def moot_class(record: Escalation, allowlist: AbstractSet[str]) -> MootClass:
    """The class whose rule decides whether *record* is moot.

    LANDING_KEYED is a harness-filed infra_issue whose remedy is the subject's
    content landing; *allowlist* is the operator's category allowlist
    (``config.escalation_revalidation_allowlist``).
    """
    if (
        record.category == 'infra_issue'
        and record.suggested_action in _LANDING_ACTIONS
        and is_harness_filed(record)
    ):
        return MootClass.LANDING_KEYED
    if record.category in allowlist:
        return MootClass.ALLOWLISTED
    if record.severity == 'info':
        return MootClass.INFO
    return MootClass.UNCOVERED


_TERMINAL_STATES: frozenset[SubjectState] = frozenset({
    SubjectState.DONE_MERGED, SubjectState.DONE, SubjectState.CANCELLED,
})

# Which subject states moot which class. LANDING_KEYED excludes plain DONE,
# which keeps task 2725's found_on_main exclusion. INFO additionally needs its
# cluster to be successor-owned or human-ruled, and never moots on LANDED.
MOOTING_STATES: Mapping[MootClass, frozenset[SubjectState]] = {
    MootClass.LANDING_KEYED: frozenset({
        SubjectState.DONE_MERGED, SubjectState.CANCELLED, SubjectState.LANDED,
    }),
    MootClass.ALLOWLISTED: _TERMINAL_STATES | {SubjectState.LANDED},
    MootClass.INFO: _TERMINAL_STATES,
    MootClass.UNCOVERED: frozenset(),
}


@dataclass(frozen=True)
class MootEvidence:
    """Everything the judge reads, gathered by the sweep in one pass.

    *subjects* maps a task id to its state; a task absent from it is UNKNOWN.
    *members* maps each cluster member id to its record, or None when it does
    not resolve. *pending_parents* is
    ``escalation/src/escalation/queue.py::index_pending_l2_parents`` over the
    WHOLE pending queue, never over the subset being judged, so a record whose
    parent is not itself judged this pass still defers to it. *successor_owned* holds the escalation ids a non-cancelled
    task names as its ``metadata.escalation_id``.
    """

    subjects: Mapping[str, SubjectState]
    members: Mapping[str, Escalation | None]
    pending_parents: Mapping[str, frozenset[str]]
    successor_owned: frozenset[str]

    def state_of(self, task_id: str) -> SubjectState:
        return self.subjects.get(task_id, SubjectState.UNKNOWN)


class Verdict(StrEnum):
    CLOSE = 'close'
    FLAG = 'flag'
    HOLD = 'hold'


class MootReason(StrEnum):
    TERMINAL_SUBJECT = 'terminal-subject'
    COPARENT_ORPHAN = 'coparent-orphan'
    NOT_ELIGIBLE = 'not-eligible'
    SUBJECT_LIVE = 'subject-live'
    DEFERRED_TO_PARENT = 'deferred-to-parent'
    CLASS_NOT_COVERED = 'class-not-covered'
    STATE_NOT_MOOTING = 'state-not-mooting'
    INFO_UNOWNED = 'info-unowned'
    MEMBER_NOT_MOOT = 'member-not-moot'
    MEMBER_UNREADABLE = 'member-unreadable'
    DECLARED_PIN = 'declared-pin'


@dataclass(frozen=True)
class MootVerdict:
    verdict: Verdict
    reason: MootReason
    subject_state: SubjectState
    blocking_members: tuple[str, ...] = ()


_SETTLED_STATES: frozenset[SubjectState] = _TERMINAL_STATES | {SubjectState.LANDED}
_JUDGED_LEVELS: frozenset[int] = frozenset({1, 2})


def is_eligible(record: Escalation) -> bool:
    """Is *record* one the judge decides at all?

    L0s belong to their workflow, then to the reaper and the info-L0 router.
    """
    return record.status == 'pending' and record.level in _JUDGED_LEVELS


def _cluster(record: Escalation, members: Mapping[str, Escalation | None]) -> list[Escalation]:
    """*record* plus its members that resolve to a record."""
    readable = (members.get(member_id) for member_id in record.members)
    return [record, *(member for member in readable if member is not None)]


def _human_ruled(record: Escalation) -> bool:
    """Has a human seat amended *record*?

    The seat is read from the amendment's ``agent_role``, which
    ``escalation/src/escalation/server.py::amend_escalation`` takes from the
    caller unless an identity header overrides it, and the amendment does not
    record which. So this signal is caller-attested, not server-attested: it
    may license only what it licenses today, closing an INFO record on a
    terminal subject, and must not be widened to any other class until the
    amendment carries server-attested identity.
    """
    return any(
        classify_resolver_tier(amendment.get('agent_role')) is SeatTier.HUMAN
        for amendment in record.amendments
    )


def _cluster_owned(cluster: Iterable[Escalation], successor_owned: frozenset[str]) -> bool:
    """Does a successor task own, or a human seat rule on, any record of *cluster*?"""
    return any(
        record.id in successor_owned or _human_ruled(record) for record in cluster
    )


def successor_lookup_ids(
    record: Escalation,
    *,
    subjects: Mapping[str, SubjectState],
    members: Mapping[str, Escalation | None],
    allowlist: AbstractSet[str],
) -> tuple[str, ...]:
    """The ids whose successor ownership :func:`judge` could read for *record*.

    Ownership decides only an INFO record on a state that moots INFO, and it is
    read over the whole cluster, so the cluster's ids are needed exactly when
    one of its records is such a record.
    """
    cluster = _cluster(record, members)
    info_states = MOOTING_STATES[MootClass.INFO]
    if any(
        moot_class(r, allowlist) is MootClass.INFO
        and subjects.get(r.task_id, SubjectState.UNKNOWN) in info_states
        for r in cluster
    ):
        return tuple(r.id for r in cluster)
    return ()


def _judge_own(
    record: Escalation, state: SubjectState, cls: MootClass, cluster_owned: bool,
) -> MootVerdict:
    """*record*'s verdict by its own class rule on its own subject *state*."""
    if state not in _SETTLED_STATES or (cls is MootClass.INFO and state is SubjectState.LANDED):
        return MootVerdict(Verdict.HOLD, MootReason.SUBJECT_LIVE, state)
    if cls is MootClass.UNCOVERED:
        return MootVerdict(Verdict.FLAG, MootReason.CLASS_NOT_COVERED, state)
    if state not in MOOTING_STATES[cls]:
        return MootVerdict(Verdict.FLAG, MootReason.STATE_NOT_MOOTING, state)
    if cls is MootClass.INFO and not cluster_owned:
        return MootVerdict(Verdict.FLAG, MootReason.INFO_UNOWNED, state)
    return MootVerdict(Verdict.CLOSE, MootReason.TERMINAL_SUBJECT, state)


def _is_coparent_orphan(l2: Escalation, members: Mapping[str, Escalation | None]) -> bool:
    """Are all of *l2*'s members closed, at least one by a SIBLING L2's cascade?

    Resolution cascades only downward, so a sibling parent's close leaves this
    L2 pending over dismissed members (esc-3713-12 after esc-3713-10 closed).
    """
    records = [members.get(member_id) for member_id in l2.members]
    closed = [r for r in records if r is not None and r.status != 'pending']
    if not records or len(closed) != len(records):
        return False
    return any(cascade_parent_id(r.resolved_by) not in (None, l2.id) for r in closed)


def _member_moot(
    member: Escalation, evidence: MootEvidence, allowlist: AbstractSet[str],
    cluster_owned: bool,
) -> bool:
    state = evidence.state_of(member.task_id)
    verdict = _judge_own(member, state, moot_class(member, allowlist), cluster_owned)
    return verdict.verdict is Verdict.CLOSE


def _judge_members(
    l2: Escalation, own: MootVerdict, evidence: MootEvidence,
    allowlist: AbstractSet[str], cluster_owned: bool,
) -> MootVerdict:
    """*own* stands only if every PENDING member of *l2* is moot by its own rule.

    queue.resolve cascades a dismiss to every member, whatever task it is on,
    so a member on a live task would have its hold released.
    """
    member_ids = tuple(dict.fromkeys(l2.members))
    unreadable = tuple(mid for mid in member_ids if evidence.members.get(mid) is None)
    if unreadable:
        return MootVerdict(Verdict.FLAG, MootReason.MEMBER_UNREADABLE, own.subject_state, unreadable)
    blocking = tuple(
        member.id
        for member in (evidence.members.get(mid) for mid in member_ids)
        if member is not None and member.status == 'pending'
        and not _member_moot(member, evidence, allowlist, cluster_owned)
    )
    if blocking:
        return MootVerdict(Verdict.FLAG, MootReason.MEMBER_NOT_MOOT, own.subject_state, blocking)
    return own


def _declared_pins(
    record: Escalation, members: Mapping[str, Escalation | None],
) -> tuple[str, ...]:
    """The open records of *record*'s cluster that a declared pin keeps open.

    The same candidate set ``escalation/src/escalation/server.py::resolve_issue``
    refuses on: only a pending record can be closed, so only its pin counts.
    """
    open_cluster = [r for r in _cluster(record, members) if r.status == 'pending']
    return tuple(d.escalation_id for d in blocking_pin_declarations(open_cluster))


def judge(
    record: Escalation, evidence: MootEvidence, allowlist: AbstractSet[str],
) -> MootVerdict:
    """Whether to CLOSE *record* as moot, FLAG it for a human, or HOLD it.

    A record some pending L2 lists, whatever its own level, is judged only
    through that parent, so the sweep never closes a member out from under a
    pending human decision. An L2 closes when it is a co-parent orphan, or
    when its own rule holds AND every pending member is moot by its own rule
    on its own task. A close that a declared pin on any open record of the
    cluster forbids is a FLAG instead.
    """
    verdict = _judge_moot(record, evidence, allowlist)
    if verdict.verdict is not Verdict.CLOSE:
        return verdict
    pinned = _declared_pins(record, evidence.members)
    if pinned:
        return MootVerdict(Verdict.FLAG, MootReason.DECLARED_PIN, verdict.subject_state, pinned)
    return verdict


def _judge_moot(
    record: Escalation, evidence: MootEvidence, allowlist: AbstractSet[str],
) -> MootVerdict:
    """:func:`judge`'s verdict before declared pins are consulted."""
    state = evidence.state_of(record.task_id)
    if not is_eligible(record):
        return MootVerdict(Verdict.HOLD, MootReason.NOT_ELIGIBLE, state)
    if evidence.pending_parents.get(record.id):
        return MootVerdict(Verdict.HOLD, MootReason.DEFERRED_TO_PARENT, state)
    if record.level == 2 and _is_coparent_orphan(record, evidence.members):
        return MootVerdict(Verdict.CLOSE, MootReason.COPARENT_ORPHAN, state)
    cluster_owned = _cluster_owned(
        _cluster(record, evidence.members), evidence.successor_owned,
    )
    own = _judge_own(record, state, moot_class(record, allowlist), cluster_owned)
    if own.verdict is not Verdict.CLOSE or not record.members:
        return own
    return _judge_members(record, own, evidence, allowlist, cluster_owned)
