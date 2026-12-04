"""The post-rebase re-verify gate's decision, and its durable ``merge_reverify_gate`` row.

``gates.py::_reverify_rebased_tree`` decides, for a request whose verified
merge was rebased onto a moved main, whether that rebased tree may advance
without a fresh verify. ``ReverifyGateReason`` names every way the decision
can go, and is the one home of which reasons skip the verify, which run the
full gate, and which ``GateClearance`` a skip or a passing verify yields.
``ReverifyGateDecision`` records the facts the decision was made on, and
carries what an inline verify runs: the history leg command of a
``same_tree_history_leg`` decision, or the docs checks of a ``docs_delta`` one;
``event_data`` renders the facts as the row's payload.

The row is written BEFORE any re-verify runs, so it states what the gate
decided, not how a fired re-verify ended: that verdict is the ``merge_verify``
row with the same task id and merge sha, and the clearance a request advanced
on is its ``merge_attempt{gate_retry}`` row. A re-verify handed back as a
``ReverifyDispatch`` runs as the rebased head's own dispatch, so its verdict is
that dispatch's ordinary ``merge_verify`` row. A ``docs_delta`` decision's docs
checks run inline, never as a dispatch (task 6661): their verdict is that
verify's ``merge_verify`` and ``merge_gate_resolution`` rows, which follow the
gate row.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from orchestrator.event_store import EventStore, EventType
from orchestrator.narrow_gate_class import GateMiss, MergeGateResolution
from orchestrator.narrow_gate_plan import NarrowGateDecision, planned_commands

MAX_RECORDED_OVERLAP_PATHS = 10
MAX_LOGGED_OVERLAP_PATHS = 5


class GateClearance(StrEnum):
    """Why a rebased tree cleared ``gates.py::_reverify_rebased_tree`` (task 6647)."""

    same_tree = 'same_tree'
    """The rebased tree is byte-identical to the tree whose verify passed."""
    disjoint = 'disjoint'
    """Footprint-disjoint from trusted drift; see ``gates.py::_disjoint_skip_blockers``."""
    reverified = 'reverified'
    """A full re-verify of the rebased tree passed."""
    history_leg = 'history_leg'
    """The rebased tree is the verified tree, and the project's declared history leg passed."""
    docs_delta = 'docs_delta'
    """The intervening main delta was docs-class and the docs checks passed on the rebased tree."""


class ReverifyGateReason(StrEnum):
    """How the gate decided one rebased tree: a skip clears at once, any other reason clears on a passing verify."""

    same_tree = 'same_tree'
    """The rebased tree is the verified tree (only under ``merge_gate_history_pure``)."""
    disjoint = 'disjoint'
    """No path overlap, and the disjointness premises hold."""
    disjoint_untrusted = 'disjoint_untrusted'
    """No path overlap, but a premise of the disjointness inference failed."""
    overlap = 'overlap'
    """The branch and the intervening main delta touched a common path."""
    overlap_unknown = 'overlap_unknown'
    """The overlap probe failed, so the overlap is unknown."""
    same_tree_history_leg = 'same_tree_history_leg'
    """The rebased tree is the verified tree, but the project declares a history leg, so only
    that leg runs (``merge_gate_history_pure`` with ``merge_gate_history_test_command``)."""
    docs_delta = 'docs_delta'
    """The intervening main delta and the rebased tree's own delta are docs-class, so only the
    docs checks run, inline (``narrow_merge_gate.reverify_docs_delta``, task 6661)."""

    @property
    def skip_clearance(self) -> GateClearance | None:
        return _SKIP_CLEARANCE.get(self)

    @property
    def reverifies(self) -> bool:
        return self not in _SKIP_CLEARANCE

    @property
    def runs_full_gate(self) -> bool:
        """It re-verifies the rebased tree under the full merge gate, not an inline leg."""
        return self.reverifies and self not in _INLINE_VERIFY_CLEARANCE

    @property
    def verified_clearance(self) -> GateClearance:
        """The clearance a passing verify under this reason earns; a skip runs no verify, so has none."""
        if not self.reverifies:
            raise ValueError(f'reason {self} skips the verify, so no verify clears it')
        return _INLINE_VERIFY_CLEARANCE.get(self, GateClearance.reverified)


_SKIP_CLEARANCE: Mapping[ReverifyGateReason, GateClearance] = {
    ReverifyGateReason.same_tree: GateClearance.same_tree,
    ReverifyGateReason.disjoint: GateClearance.disjoint,
}
_INLINE_VERIFY_CLEARANCE: Mapping[ReverifyGateReason, GateClearance] = {
    ReverifyGateReason.same_tree_history_leg: GateClearance.history_leg,
    ReverifyGateReason.docs_delta: GateClearance.docs_delta,
}
@dataclasses.dataclass(frozen=True)
class DecidedGate:
    """A narrow gate decided before its verify runs, over the delta from *base_sha* to the merge it verifies.

    The re-verify gate hands its docs checks to its inline verify this way (task 6661): *base_sha*
    is the verified tree, whose delta to the rebased tree the docs checks were chosen for. The
    docs lane hands its own (``merge_lane/docs_landing.py``, task 10996); *decided_by* names
    which, for the ``merge_gate_resolution`` row.
    """

    decision: NarrowGateDecision
    base_sha: str
    decided_by: Literal['reverify_gate', 'docs_lane'] = 'reverify_gate'


_DOCS_ARM_REPLACES = frozenset({ReverifyGateReason.overlap, ReverifyGateReason.disjoint_untrusted})
"""The full-gate reasons the docs arm may replace, and so the only ones that may record its miss."""


@dataclasses.dataclass(frozen=True)
class ReverifyGateDecision:
    task_id: str
    reason: ReverifyGateReason
    merge_sha: str
    verified_merge_sha: str
    rebased_from: str
    rebased_onto: str
    overlap: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    history_leg_command: str | None = None
    docs_gate: NarrowGateDecision | None = None
    docs_miss: GateMiss | None = None
    docs_replaced: ReverifyGateReason | None = None
    """The full-gate reason a ``docs_delta`` decision replaced; its overlap paths or blockers stay recorded."""

    def __post_init__(self) -> None:
        docs_delta = self.reason is ReverifyGateReason.docs_delta
        arm = self.docs_replaced if docs_delta else self.reason
        overlap_fits = bool(self.overlap) == (arm is ReverifyGateReason.overlap)
        blockers_fit = bool(self.blockers) == (arm is ReverifyGateReason.disjoint_untrusted)
        leg = self.history_leg_command
        leg_fits = (leg is not None) == (
            self.reason is ReverifyGateReason.same_tree_history_leg
        ) and (leg is None or bool(leg.strip()))
        docs_gate = None if self.docs_gate is None else self.docs_gate.resolution
        docs_gate_fits = (docs_gate is MergeGateResolution.DOCS) if docs_delta else docs_gate is None
        replaced_fits = (self.docs_replaced in _DOCS_ARM_REPLACES) if docs_delta else self.docs_replaced is None
        docs_miss_fits = self.docs_miss is None or self.reason in _DOCS_ARM_REPLACES
        if not (
            overlap_fits and blockers_fit and leg_fits and docs_gate_fits and replaced_fits and docs_miss_fits
        ):
            raise ValueError(
                f'ReverifyGateDecision for task {self.task_id}: reason {self.reason} '
                f'requires overlap paths exactly for overlap, blockers exactly for '
                f'disjoint_untrusted (or a docs_delta that replaced it), a non-blank history leg '
                f'command exactly for same_tree_history_leg, a docs_gate docs decision and a '
                f'docs_replaced overlap or disjoint_untrusted exactly for docs_delta, and a '
                f'docs_miss only for overlap or disjoint_untrusted; got '
                f'overlap={self.overlap!r}, blockers={self.blockers!r}, '
                f'history_leg_command={leg!r}, '
                f'docs_gate={None if docs_gate is None else docs_gate.value!r}, '
                f'docs_replaced={None if self.docs_replaced is None else str(self.docs_replaced)!r}, '
                f'docs_miss={self.docs_miss!r}'
            )

    @property
    def reverifies(self) -> bool:
        return self.reason.reverifies

    @property
    def decided_gate(self) -> DecidedGate | None:
        """The docs checks a ``docs_delta`` decision hands its inline verify; None for every other reason."""
        return None if self.docs_gate is None else DecidedGate(self.docs_gate, base_sha=self.verified_merge_sha)

    @property
    def dispatches(self) -> bool:
        """A full re-verify of the rebased tree, which a single-branch caller runs as a dispatch."""
        return self.reason.runs_full_gate

    def event_data(self) -> dict:
        docs_paths = () if self.docs_gate is None else self.docs_gate.changed_paths
        docs_plan = None if self.docs_gate is None else self.docs_gate.plan
        return {
            'reason': str(self.reason),
            'reverify': self.reverifies,
            'full_gate': self.reason.runs_full_gate,
            'merge_sha': self.merge_sha,
            'verified_merge_sha': self.verified_merge_sha,
            'rebased_from': self.rebased_from,
            'rebased_onto': self.rebased_onto,
            'overlap': list(self.overlap[:MAX_RECORDED_OVERLAP_PATHS]),
            'overlap_total': len(self.overlap),
            'blockers': list(self.blockers),
            'docs_paths': list(docs_paths[:MAX_RECORDED_OVERLAP_PATHS]),
            'docs_paths_total': len(docs_paths),
            'docs_commands': None if docs_plan is None else list(planned_commands(docs_plan)),
            'docs_miss': None if self.docs_miss is None else {
                'reason': str(self.docs_miss.reason), 'path': self.docs_miss.path,
            },
            'docs_replaced': None if self.docs_replaced is None else str(self.docs_replaced),
        }


@dataclasses.dataclass(frozen=True)
class ReverifyDispatch:
    """A gate decision whose full re-verify the caller runs as the rebased head's dispatch."""

    decision: ReverifyGateDecision

    def __post_init__(self) -> None:
        if not self.decision.dispatches:
            raise ValueError(
                f'ReverifyDispatch for task {self.decision.task_id}: reason '
                f'{self.decision.reason} does not dispatch; only a decision that '
                f'runs the full gate can be handed back as a dispatch'
            )


def emit_reverify_gate_decision(
    event_store: EventStore | None, decision: ReverifyGateDecision,
) -> None:
    if event_store is None:
        return
    event_store.emit(
        EventType.merge_reverify_gate,
        task_id=decision.task_id,
        phase='merge',
        data=decision.event_data(),
    )
