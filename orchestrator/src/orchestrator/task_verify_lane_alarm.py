"""Report a remote task verify that wanted its lane and built cold.

PRD ``plans/task-verify-lanes-prd.md`` §5 C9, as aligned by Leo's 2026-11-23
ruling (task 11488): the executing host has no escalation queue, so the
dispatcher reports each remote result whose lane facts show a lane wanted and
not obtained, at its first occurrence, through the shared cold-fallback
reporter. ``cold_fallback.py`` holds the policy: which cold builds are
fallbacks, the record and its deduplication. A report never changes a verdict
or benches a host.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from orchestrator.cold_fallback import (
    ColdFallback,
    ColdFallbackReporter,
    ColdFallbackSite,
    ShortfallReason,
    WarmShortfall,
)
from orchestrator.task_verify_lane import LANE_NAME_PREFIX, LaneNote

if TYPE_CHECKING:
    from orchestrator.verify import VerifyResult

LANE_NOTE_SHORTFALLS: Mapping[LaneNote, ShortfallReason] = {
    LaneNote.NO_FREE_LANE: ShortfallReason.NO_FREE_LANE,
    LaneNote.LANE_ROOT_UNAVAILABLE: ShortfallReason.LANE_ROOT_UNAVAILABLE,
    LaneNote.LANE_PREPARE_FAILED: ShortfallReason.LANE_PREPARE_FAILED,
    LaneNote.KEPT_DROPPED_LOW_DISK: ShortfallReason.KEPT_DROPPED_LOW_DISK,
    LaneNote.LANE_RECREATED: ShortfallReason.LANE_RECREATED,
}


class DegradedLaneAlarm:
    """Translates a remote result's lane facts into a ``task_verify_lane`` cold-fallback report."""

    def __init__(self, cold_fallbacks: ColdFallbackReporter) -> None:
        self._cold_fallbacks = cold_fallbacks

    def observe(self, host: str, result: VerifyResult, *, commit: str) -> ColdFallback | None:
        """Report *result* when its lane note says a lane was wanted and nothing was kept; never raises.

        Lanes off, a kept build, and a new or reset lane's first run (a lane
        and no note) are deliberate and report nothing.
        """
        if not result.host_lane_note or result.host_lane_kept:
            return None
        return self._cold_fallbacks.report(
            ColdFallbackSite.TASK_VERIFY_LANE,
            _shortfall(result),
            commit=commit,
            wanted_lane=result.host_lane or LANE_NAME_PREFIX,
            host=host,
        )


def _shortfall(result: VerifyResult) -> WarmShortfall:
    """The note as a shortfall reason. Both ends run one commit (PRD C7), so an unknown note
    cannot occur; if one does, it is still reported, as LANE_PREPARE_FAILED with the raw note."""
    note = result.host_lane_note
    reason = LANE_NOTE_SHORTFALLS.get(LaneNote(note)) if note in LaneNote else None
    lane = result.host_lane or 'a throwaway worktree'
    detail = (
        f'lane note {note!r}: the remote task verify ran in {lane} with no kept build. '
        'Inspect the host: orchestrator verify-lanes status --config <host yaml>; '
        'clear kept state: orchestrator verify-lanes reset --config <host yaml>'
    )
    return WarmShortfall(reason or ShortfallReason.LANE_PREPARE_FAILED, detail)
