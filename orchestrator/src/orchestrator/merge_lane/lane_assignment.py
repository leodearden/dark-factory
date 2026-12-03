"""Which lane the queue places a merge request in.

A docs-only request a submitter put in the normal lane is placed in the docs
lane, which is picked after high and before normal (task 10996). Rationale and
the landing it gets there: docs/narrow-merge-gate.md.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, get_args

from orchestrator.merge_lane.types import MergeLaneName, MergeRequest, SubmitterLane
from orchestrator.narrow_gate_class import MergeGateResolution, MissReason
from orchestrator.narrow_gate_delta import classify_branch_docs_change

logger = logging.getLogger('orchestrator.merge_lane')


@dataclass(frozen=True)
class LaneAssignment:
    """What the queue decided about a request's lane at intake.

    *returned_from_docs* is the miss that sent a docs-lane request back to the
    normal lane at landing; once set, the request is no longer docs-lane eligible.
    """

    submitted: SubmitterLane
    docs_only: bool
    returned_from_docs: MissReason | None = None

    @property
    def lane(self) -> MergeLaneName:
        if self.docs_only and self.submitted == 'normal' and self.returned_from_docs is None:
            return 'docs'
        return self.submitted

    @property
    def docs_lane_eligible(self) -> bool:
        """Whether the request may sit in the docs lane: docs only, and not already returned from it."""
        return self.docs_only and self.returned_from_docs is None


LaneAssigner = Literal['queue', 'submitter']


def lane_assigned_by(lane: MergeLaneName) -> LaneAssigner:
    """Who chose *lane*: the submitter for a :data:`SubmitterLane`, the queue for any other."""
    return 'submitter' if lane in get_args(SubmitterLane) else 'queue'


async def assign_queue_lane(req: MergeRequest) -> LaneAssignment | None:
    """The lane assignment for *req*; None, reading no git, while the narrow merge gate is off."""
    gate = req.config.narrow_merge_gate
    if not gate.enabled:
        return None
    submitted: SubmitterLane = 'high' if req.lane == 'high' else 'normal'
    return LaneAssignment(submitted=submitted, docs_only=await _is_docs_only(req, gate.docs_paths))


async def _is_docs_only(req: MergeRequest, docs_paths: list[str]) -> bool:
    try:
        classification = await classify_branch_docs_change(
            req.config.project_root, req.config.git.main_branch,
            req.snapshot_tip or req.branch.full_name, docs_paths,
        )
    except Exception:
        logger.warning(
            'merge_queue: docs-lane classification of %s (%s) raised; it is not docs-only',
            req.request_id, req.branch.full_name, exc_info=True,
        )
        return False
    return classification.resolution is MergeGateResolution.DOCS
