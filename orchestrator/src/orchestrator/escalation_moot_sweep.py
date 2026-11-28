"""Gather moot evidence for the open L1/L2 escalations and act on the verdicts.

One pass reads every subject task's status in one batch, fetches only the
evidence the judge can use (a task row for a done subject, a merge marker for
a running subject no workflow is finishing, a successor lookup for an info
record on a terminal subject), asks ``orchestrator/src/orchestrator/escalation_moot.py::judge``
about each record, and then closes the moot ones and flags the ones a human
must decide.

The queue is the only state it touches, and it is passed in. Evidence comes
through :class:`MootEvidencePorts`; :class:`SchedulerMootEvidence` adapts the
scheduler and git to it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from escalation.amendments import RepeatScope
from escalation.models import Escalation, cascade_parent_id
from escalation.queue import EscalationQueue, ResolveOutcome, blank_resolve_outcome
from shared.task_statuses import TaskStatus

# Named for its first caller; here it is a general task-metadata client.
from orchestrator.chronic_flake import (
    SchedulerChronicFlakeTaskClient as SchedulerTaskMetadataClient,
)
from orchestrator.chronic_flake import SchedulerTaskStore
from orchestrator.escalation_moot import (
    MootEvidence,
    MootReason,
    MootVerdict,
    SubjectState,
    Verdict,
    is_eligible,
    judge,
    needs_landing_evidence,
    subject_state,
    successor_lookup_ids,
)
from orchestrator.event_store import EventStore, EventType

logger = logging.getLogger(__name__)

SWEEP_ROLE = 'harness-escalation-revalidation-sweep'
# A distinct class, not 'benign', so swept records stay findable as their own
# dashboard dimension (task 2724).
RESOLUTION_CLASS = 'moot-terminal-subject'

_SUCCESSOR_STATUSES: tuple[str, ...] = tuple(
    status for status in TaskStatus if status is not TaskStatus.CANCELLED
)


class MootEvidencePorts(Protocol):
    async def get_statuses(self, ids: list[str]) -> tuple[dict[str, str], Exception | None]: ...

    async def get_task(self, task_id: str) -> dict | None: ...

    async def merge_marker(self, task_id: str) -> str | None: ...

    def workflow_live(self, task_id: str) -> bool: ...

    async def successor_escalation_ids(self, ids: Iterable[str]) -> frozenset[str]: ...


@dataclass(frozen=True)
class MootPassResult:
    closed: frozenset[str]
    flagged: frozenset[str]


class MootSweep:
    def __init__(
        self,
        *,
        queue: EscalationQueue,
        ports: MootEvidencePorts,
        allowlist: AbstractSet[str],
        event_store: EventStore | None = None,
    ) -> None:
        self._queue = queue
        self._ports = ports
        self._allowlist = allowlist
        self._event_store = event_store

    async def run(self, records: list[Escalation]) -> MootPassResult:
        """Judge every pending L1/L2 in *records* and apply the verdicts.

        *records* may be any subset of the pending queue. The parents a record
        defers to are read from the queue itself, so a parent left out of
        *records* still holds its members.
        """
        candidates = [r for r in records if is_eligible(r)]
        if not candidates:
            return MootPassResult(frozenset(), frozenset())
        members = self._read_members(candidates)
        subjects = await self._subject_states(candidates, members)
        evidence = MootEvidence(
            subjects=subjects,
            members=members,
            pending_parents=self._queue.pending_l2_parents(r.id for r in candidates),
            successor_owned=await self._successor_owned(candidates, subjects, members),
        )
        closed: set[str] = set()
        flagged: set[str] = set()
        for record in candidates:
            try:
                verdict = judge(record, evidence, self._allowlist)
                if verdict.verdict is Verdict.CLOSE:
                    if self._close(record, verdict, members):
                        closed.add(record.id)
                elif verdict.verdict is Verdict.FLAG:
                    self._flag(record, verdict)
                    flagged.add(record.id)
            except Exception:
                logger.warning(
                    'Escalation-revalidation-sweep: failed on %s; skipping it this pass',
                    record.id, exc_info=True,
                )
        return MootPassResult(frozenset(closed), frozenset(flagged))

    def _read_members(self, candidates: list[Escalation]) -> dict[str, Escalation | None]:
        member_ids = dict.fromkeys(
            mid for record in candidates if record.level == 2 for mid in record.members
        )
        return {mid: self._queue.get(mid) for mid in member_ids}

    async def _subject_states(
        self, candidates: list[Escalation], members: Mapping[str, Escalation | None],
    ) -> dict[str, SubjectState]:
        task_ids = {record.task_id for record in candidates} | {
            m.task_id for m in members.values() if m is not None and m.status == 'pending'
        }
        statuses, err = await self._ports.get_statuses(sorted(task_ids))
        if err is not None:
            logger.info(
                'Escalation-revalidation-sweep: get_statuses failed (%s); judging '
                'every subject as unknown this pass', err,
            )
            statuses = {}
        return {tid: await self._subject_state(tid, statuses.get(tid)) for tid in task_ids}

    async def _subject_state(self, task_id: str, status: str | None) -> SubjectState:
        task = await self._ports.get_task(task_id) if status == TaskStatus.DONE else None
        landed = (
            needs_landing_evidence(status)
            and not self._ports.workflow_live(task_id)
            and await self._ports.merge_marker(task_id) is not None
        )
        return subject_state(status, task, landed=landed)

    async def _successor_owned(
        self, candidates: list[Escalation], subjects: Mapping[str, SubjectState],
        members: Mapping[str, Escalation | None],
    ) -> frozenset[str]:
        ids = dict.fromkeys(
            esc_id
            for record in candidates
            for esc_id in successor_lookup_ids(
                record, subjects=subjects, members=members, allowlist=self._allowlist,
            )
        )
        if not ids:
            return frozenset()
        return await self._ports.successor_escalation_ids(ids)

    def _close(
        self, record: Escalation, verdict: MootVerdict,
        members: Mapping[str, Escalation | None],
    ) -> bool:
        """Dismiss *record*; False when another closer got there first."""
        outcome: ResolveOutcome = blank_resolve_outcome()
        self._queue.resolve(
            record.id, _close_text(record, verdict, members), dismiss=True,
            resolved_by=SWEEP_ROLE, resolution_class=RESOLUTION_CLASS, outcome=outcome,
        )
        if not outcome['applied']:
            logger.info(
                'Escalation-revalidation-sweep: %s was already %s (by %s); not claiming it',
                record.id, outcome['prior_status'], outcome['prior_resolved_by'],
            )
            return False
        if self._event_store is not None:
            self._event_store.emit(
                EventType.escalation_resolved,
                task_id=record.task_id,
                data={
                    'escalation_id': record.id,
                    'subject_status': verdict.subject_state.value,
                    'reason': verdict.reason.value,
                    'category': record.category,
                    'resolution_class': RESOLUTION_CLASS,
                    'level': record.level,
                },
            )
        logger.info(
            'Escalation-revalidation-sweep: closed L%d %s (%s; subject task %s is %s)',
            record.level, record.id, verdict.reason, record.task_id, verdict.subject_state,
        )
        return True

    def _flag(self, record: Escalation, verdict: MootVerdict) -> None:
        """Attach the judge's reason to *record* for a human.

        An unchanged flag is suppressed against the sweep's own latest
        amendment, whatever other roles wrote in between, so a repeat pass
        writes nothing and moves no ``updated_at``.  ``queue.amend`` runs that
        check under the per-id lock against the freshly loaded record.
        """
        summary, detail = _flag_framing(record, verdict)
        self._queue.amend(
            record.id, summary=summary, detail=detail, agent_role=SWEEP_ROLE,
            repeat_scope=RepeatScope.ROLE_LATEST,
        )


def _flag_framing(record: Escalation, verdict: MootVerdict) -> tuple[str, str]:
    """The flag's ``(summary, detail)``: a pure function of the verdict."""
    blocking = ', '.join(verdict.blocking_members) or 'none'
    summary = (
        f'escalation-revalidation-sweep: subject task {record.task_id} is '
        f'{verdict.subject_state}, but this record was not auto-closed '
        f'({verdict.reason})'
    )
    detail = (
        f'reason={verdict.reason}; subject_state={verdict.subject_state}; '
        f'blocking_members={blocking}. A human must decide whether it is moot.'
    )
    return summary, detail


def _sibling_parents(l2: Escalation, members: Mapping[str, Escalation | None]) -> list[str]:
    """The other L2s whose cascades closed *l2*'s members."""
    closers = (
        cascade_parent_id(member.resolved_by)
        for member in (members.get(mid) for mid in l2.members)
        if member is not None
    )
    return sorted({parent for parent in closers if parent is not None and parent != l2.id})


def _close_text(
    record: Escalation, verdict: MootVerdict, members: Mapping[str, Escalation | None],
) -> str:
    if verdict.reason is MootReason.COPARENT_ORPHAN:
        siblings = ', '.join(_sibling_parents(record, members))
        return (
            f'escalation-revalidation-sweep: every member is closed, by sibling L2 '
            f'{siblings}: co-parent orphan, auto-closed (close_only).'
        )
    return (
        f'escalation-revalidation-sweep: subject task {record.task_id} is '
        f'{verdict.subject_state}: escalation moot, auto-closed (close_only).'
    )


class MootTaskStore(SchedulerTaskStore, Protocol):
    async def get_statuses(
        self, ids: list[str] | None = ...,
    ) -> tuple[dict[str, str], Exception | None]: ...

    async def get_task(self, task_id: str, /) -> dict | None: ...


class MergeMarkerSource(Protocol):
    async def find_merge_marker(
        self, branch: str, *, gate_on_existing_ref: bool = ...,
    ) -> str | None: ...


class SchedulerMootEvidence:
    """:class:`MootEvidencePorts` over the scheduler, git and the harness's liveness view."""

    def __init__(
        self,
        scheduler: MootTaskStore,
        git_ops: MergeMarkerSource,
        branch_prefix: str,
        project_root: str | Path,
        *,
        workflow_live: Callable[[str], bool],
    ) -> None:
        self._scheduler = scheduler
        self._git_ops = git_ops
        self._branch_prefix = branch_prefix
        self._tasks = SchedulerTaskMetadataClient(scheduler, project_root)
        self._workflow_live = workflow_live

    async def get_statuses(self, ids: list[str]) -> tuple[dict[str, str], Exception | None]:
        return await self._scheduler.get_statuses(ids)

    async def get_task(self, task_id: str) -> dict | None:
        return await self._scheduler.get_task(task_id)

    async def merge_marker(self, task_id: str) -> str | None:
        """The landing marker on main; the default gate refuses one while the branch exists."""
        return await self._git_ops.find_merge_marker(f'{self._branch_prefix}{task_id}')

    def workflow_live(self, task_id: str) -> bool:
        return self._workflow_live(task_id)

    async def successor_escalation_ids(self, ids: Iterable[str]) -> frozenset[str]:
        """The ids a non-cancelled task names as its ``metadata.escalation_id``.

        A failed lookup reads as not owned, so the record is flagged, never closed.
        """
        owned: set[str] = set()
        for esc_id in ids:
            rows, err = await self._tasks.find_tasks_by_metadata(
                'escalation_id', esc_id, statuses=_SUCCESSOR_STATUSES,
            )
            if err is None and rows:
                owned.add(esc_id)
        return frozenset(owned)
