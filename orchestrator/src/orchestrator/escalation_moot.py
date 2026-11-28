"""Decide, from evidence, whether an open escalation is moot.

A record is moot when the thing it holds open no longer needs a decision: its
subject task finished, was cancelled, or landed on main.  Which of those
states moots a record depends on the record's class, and the one table naming
that is :data:`MOOTING_STATES`.

Pure: no I/O, no queue, no scheduler.  The evidence is gathered and the
verdicts applied by ``orchestrator/src/orchestrator/escalation_moot_sweep.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from enum import StrEnum
from typing import Any

from escalation.classify import (
    DONE_STEP_COMMIT_SUGGESTED_ACTION,
    SCOPE_DIVERGENCE_SUGGESTED_ACTION,
    is_harness_filed,
)
from escalation.models import Escalation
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
    if landed and status in _LANDABLE_STATUSES:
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
