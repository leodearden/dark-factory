"""The already-landed gate's memo of silent-abstain verdicts (task 8075).

The gate (``orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate``)
runs ``branch_work_landed`` for every live-branch candidate on every consult,
and a branch whose work is not on main is rejected the same way each time. This
memo remembers such a reject, so the next consult abstains without the git
work. It holds only rejects the gate abstains on silently, whose one side
effect is the transition-gated ``landing_evidence_rejected`` observe
(``orchestrator/src/orchestrator/landing_reject_emission.py``). The off-main
arm's escalated ``no_attribution``, every veto and every flip are re-decided on
every consult.

THE KEY IS COMPLETE. ``branch_work_landed`` reads the branch tip, live main and
``metadata['branch_base_sha']``, plus ``git.commit_citation_pattern``, which is
restart tier and so fixed for the memo's lifetime. ``SilentAbstainKey`` carries
the first three and the task id, so an equal key means an equal verdict. One
residue remains: the patch-id tier behind ``no_attribution`` calls
``GitOps.find_equivalent_commit``, which swallows its own errors and searches up
to the main checkout's HEAD, not the keyed main sha. A transient failure there
is held as a reject until the key changes or the task is dispatched.

``git_error`` IS NEVER MEMOISED. It describes the detector, not the task, and
``LANDING_TALLY`` and the landing-detector storm escape must keep seeing it
repeat. For the same reason a verdict whose ``probe['evidence_source']`` is
``merge_base_unresolved`` is never memoised, though its reason is
``no_attribution``. ``MEMOISABLE_REASONS`` is an allowlist, so a reason added
later is not memoised by default.

THE BOUND. Entries for one main sha at a time, all dropped when a key names
another. One entry per task id, dropped when a lookup sees a different tip or
base, and by ``forget`` when the task is dispatched. A FIFO cap is the backstop.

SAFETY. The memo only ever answers abstain, so a stale entry costs at most a
missed auto-done until the next consult reads a moved main. A hit skips
``LANDING_TALLY`` and the reject observe. The observe would be silent anyway,
because the signature it compares is unchanged, unless the reject went
unannounced (no event store, or a raising emit); that retry then waits until
the key changes or the task is dispatched.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from orchestrator.merge_lane.landing_evidence import LandingReason, LandingVerdict

if TYPE_CHECKING:
    from orchestrator.already_landed_tick_view import AlreadyLandedTickView

DEFAULT_MAX_ENTRIES = 4096

MEMOISABLE_REASONS: frozenset[LandingReason] = frozenset({
    LandingReason.not_landed,
    LandingReason.no_op_landing,
    LandingReason.degenerate_branch,
    LandingReason.no_attribution,
})

_UNRESOLVED_FORK_POINT = 'merge_base_unresolved'


@dataclass(frozen=True)
class SilentAbstainKey:
    task_id: str
    branch_tip_sha: str
    main_sha: str
    branch_base_sha: str | None


def silent_abstain_key(
    task_id: str,
    *,
    branch_tip_sha: str | None,
    tick_view: AlreadyLandedTickView | None,
    metadata: Mapping[str, Any],
) -> SilentAbstainKey | None:
    """The key for one gate judgement; ``None`` when the tip or main is unknown."""
    if branch_tip_sha is None or tick_view is None or tick_view.main_sha is None:
        return None
    branch_base_sha = metadata.get('branch_base_sha')
    return SilentAbstainKey(
        task_id=task_id,
        branch_tip_sha=branch_tip_sha,
        main_sha=tick_view.main_sha,
        branch_base_sha=None if branch_base_sha is None else str(branch_base_sha),
    )


def _is_memoisable(verdict: LandingVerdict) -> bool:
    if verdict.accepted or verdict.probe.get('evidence_source') == _UNRESOLVED_FORK_POINT:
        return False
    try:
        return LandingReason(verdict.reason) in MEMOISABLE_REASONS
    except ValueError:
        return False


class SilentAbstainMemo:
    """Silent-abstain keys under the current main sha, at most one per task id."""

    def __init__(self, *, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError(f'SilentAbstainMemo needs max_entries >= 1, got {max_entries}')
        self._max_entries = max_entries
        self._main_sha: str | None = None
        self._entries: dict[str, SilentAbstainKey] = {}

    def holds(self, key: SilentAbstainKey | None) -> bool:
        if key is None:
            return False
        self._follow_main(key.main_sha)
        if self._entries.get(key.task_id) == key:
            return True
        self._entries.pop(key.task_id, None)
        return False

    def remember(self, key: SilentAbstainKey | None, verdict: LandingVerdict) -> None:
        if key is None or not _is_memoisable(verdict):
            return
        self._follow_main(key.main_sha)
        self._entries.pop(key.task_id, None)
        while len(self._entries) >= self._max_entries:
            del self._entries[next(iter(self._entries))]
        self._entries[key.task_id] = key

    def forget(self, task_id: str) -> None:
        self._entries.pop(task_id, None)

    def __len__(self) -> int:
        return len(self._entries)

    def _follow_main(self, main_sha: str) -> None:
        if main_sha != self._main_sha:
            self._entries.clear()
            self._main_sha = main_sha
