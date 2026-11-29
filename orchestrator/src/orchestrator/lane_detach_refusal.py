"""The L1 the startup lane-checkout reconciler files when it cannot detach a dead task's lane.

``Harness._reconcile_lane_checkouts`` detaches a warm lane still checked out on a deleted or
terminal task's branch; when ``GitOps.detach_lane_checkout`` refuses, it re-pins the lane and files
this record so a human preserves or discards the lane's state.  The refusal recurs on every startup
sweep, so the record is keyed to a per-lane sentinel task id and filed only while none is open.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from escalation.categories import EscalationCategory
from escalation.models import Escalation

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
            return ('No runtime pass releases a lane pinned to a task the status read no longer '
                    'returns, so this lane stays out of the warm-lane pool until this is resolved.')
        return ('The terminal-lane reconciler can release this lane without a WIP snapshot, so its '
                'unsnapshotted state can be discarded by the next lane recycle.')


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
        'The reconciler re-pinned the lane to the task fail-safe, so it is not handed to a fresh '
        'dispatch. This state does not clear by itself: every startup sweep repeats the refusal.\n\n'
        f'{refusal.consequence}\n\n'
        f'Inspect it: git -C {refusal.lane} status'
    )


def _suggested_action(refusal: LaneDetachRefusal) -> str:
    return (
        f"Preserve or discard the lane's state by hand (for an unmerged index, resolve and commit, "
        f'or `git -C {refusal.lane} merge --abort`), run `git -C {refusal.lane} checkout --detach`, '
        'then restart the orchestrator or let the next lane-checkout reconcile release it, and '
        'resolve this escalation.'
    )


def file_lane_detach_refusal(
    queue: EscalationQueue | None,
    refusal: LaneDetachRefusal,
    *,
    branch_prefix: str,
    filing_claimant_run_id: str | None,
) -> str | None:
    """File one L1 for *refusal*'s lane; None when there is no queue, one is open, or filing fails."""
    if queue is None:
        return None
    sentinel = lane_detach_refused_sentinel(refusal.lane.name)
    branch = f'{branch_prefix}{refusal.task_id}'
    try:
        if queue.has_open_l1(sentinel):
            return None
        return queue.submit(
            Escalation(
                id=queue.make_id(sentinel),
                task_id=sentinel,
                agent_role=LANE_DETACH_REFUSED_ROLE,
                severity='blocking',
                category=EscalationCategory.INFRA_ISSUE,
                summary=_summary(refusal, branch),
                detail=_detail(refusal, branch),
                suggested_action=_suggested_action(refusal),
                level=1,
                filing_claimant_run_id=filing_claimant_run_id,
            )
        )
    except Exception:
        logger.warning('could not file the detach-refused L1 for lane %s', refusal.lane, exc_info=True)
        return None
