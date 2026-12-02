"""The L1 the startup lane-checkout reconciler files when it cannot detach a dead task's lane.

``Harness._reconcile_lane_checkouts`` detaches a warm lane still checked out on a deleted or
terminal task's branch; when ``GitOps.detach_lane_checkout`` refuses, it re-pins the lane and files
this record so a human preserves or discards the lane's state.  The record is keyed to a per-lane
sentinel task id and filed through ``escalation.file_or_refresh``, so a lane has at most one open
record and every later refusal on that lane rewrites it to name the latest task and branch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from escalation.categories import EscalationCategory
from escalation.file_or_refresh import RefreshableAlarm, file_or_refresh

if TYPE_CHECKING:
    from escalation.queue import EscalationQueue

logger = logging.getLogger(__name__)

LANE_DETACH_REFUSED_ROLE: Final = 'orchestrator-lane-checkout-reconciler'
_SENTINEL_PREFIX: Final = '__lane_detach_refused__'


def lane_detach_refused_sentinel(lane_name: str) -> str:
    return _SENTINEL_PREFIX + lane_name


@dataclass(frozen=True)
class LaneDetachRefusal:
    """A refused detach; ``task_status`` None means a healthy status read no longer returns the task."""

    task_id: str
    lane: Path
    task_status: str | None

    @property
    def status_phrase(self) -> str:
        return 'deleted' if self.task_status is None else f'terminal ({self.task_status})'

    @property
    def consequence(self) -> str:
        if self.task_status is None:
            return ('While the lane stays on this branch, every startup sweep repeats the refusal '
                    'and re-pins it.')
        return ('This lane may still be released and recycled for another task before you act, '
                'and a recycle discards its state, so check it is still on this branch first.')


def _summary(refusal: LaneDetachRefusal, branch: str) -> str:
    return (
        f'Lane {refusal.lane} is still checked out on {branch} of {refusal.status_phrase} task '
        f'{refusal.task_id}: the reconciler could not snapshot its WIP or detach it'
    )[:200]


def _detail(refusal: LaneDetachRefusal, branch: str) -> str:
    return (
        f'Lane: {refusal.lane}\n'
        f'Branch: {branch}\n'
        f'Task: {refusal.task_id} ({refusal.status_phrase})\n\n'
        'The startup lane-checkout reconciler asked GitOps.detach_lane_checkout to free this '
        'branch and it refused: an unmerged index, a failed `git commit` of the WIP snapshot, or a '
        "failed `git checkout --detach`. The exact reason is on the orchestrator journal's "
        "'detach_lane_checkout:' ERROR line.\n\n"
        f'The reconciler re-pinned the lane to the task fail-safe. {refusal.consequence}\n\n'
        f'Inspect it: git -C {refusal.lane} status'
    )


def _suggested_action(lane: Path) -> str:
    return (
        f'First run `git -C {lane} branch --show-current`. If it does not print the Branch named '
        "in this escalation's detail, the lane was recycled and that state is gone: touch nothing "
        "and just resolve this escalation. Otherwise preserve or discard the lane's state by hand "
        f'(for an unmerged index, resolve and commit, or `git -C {lane} merge --abort`), run '
        f'`git -C {lane} checkout --detach`, then restart the orchestrator or let the next '
        'lane-checkout reconcile release it, and resolve this escalation.'
    )


def _alarm(lane: Path) -> RefreshableAlarm:
    return RefreshableAlarm(
        task_id=lane_detach_refused_sentinel(lane.name),
        level=1,
        agent_role=LANE_DETACH_REFUSED_ROLE,
        severity='blocking',
        category=EscalationCategory.INFRA_ISSUE,
        suggested_action=_suggested_action(lane),
    )


def file_lane_detach_refusal(
    queue: EscalationQueue | None,
    refusal: LaneDetachRefusal,
    *,
    branch_prefix: str,
    filing_claimant_run_id: str | None,
) -> str | None:
    """File or refresh *refusal*'s lane L1 and return its id; None when there is no queue or filing fails."""
    if queue is None:
        return None
    branch = f'{branch_prefix}{refusal.task_id}'
    try:
        return file_or_refresh(
            queue,
            _alarm(refusal.lane),
            summary=_summary(refusal, branch),
            detail=_detail(refusal, branch),
            filing_claimant_run_id=filing_claimant_run_id,
        ).id
    except Exception:
        logger.warning('could not file the detach-refused L1 for lane %s', refusal.lane, exc_info=True)
        return None
