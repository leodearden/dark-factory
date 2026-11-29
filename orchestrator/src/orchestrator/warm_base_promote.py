"""When to promote the persistent merge-verify lane's build into the warm-lane base.

The policy is task 6696's ruling 2, promote by need: a landing's build is
promoted only when the base is more than N first-parent commits behind main,
or at once when a build input (Cargo.lock, the toolchain file, cargo config)
differs between the base's stamp and the offered build. The only caller is
``orchestrator/src/orchestrator/git_ops.py::GitOps::promote_warm_base_if_due``.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PromoteReason(StrEnum):
    STAMP_UNREADABLE = 'stamp_unreadable'
    STAMP_UNRESOLVABLE = 'stamp_unresolvable'
    BUILD_INPUTS_CHANGED = 'build_inputs_changed'
    BEHIND = 'behind'
    WITHIN_LAG = 'within_lag'
    PIN_FAILED = 'pin_failed'


_DUE_REASONS = frozenset({
    PromoteReason.STAMP_UNREADABLE,
    PromoteReason.STAMP_UNRESOLVABLE,
    PromoteReason.BUILD_INPUTS_CHANGED,
    PromoteReason.BEHIND,
})


@dataclass(frozen=True)
class BaseLag:
    """How far the base's stamp is from main and from the offered build; None is unmeasured."""

    stamp: str | None
    landings_behind: int | None
    build_inputs_changed: bool | None


@dataclass(frozen=True)
class PromotePolicy:
    max_landings_behind: int
    on_change_paths: tuple[str, ...]


@dataclass(frozen=True)
class PromoteDecision:
    reason: PromoteReason
    lag: BaseLag | None

    @property
    def due(self) -> bool:
        return self.reason in _DUE_REASONS


def decide_promote(lag: BaseLag, policy: PromotePolicy) -> PromoteDecision:
    """Unknown stamps fail toward freshness; changed build inputs beat a small lag."""
    if lag.stamp is None:
        return PromoteDecision(PromoteReason.STAMP_UNREADABLE, lag)
    if lag.landings_behind is None or lag.build_inputs_changed is None:
        return PromoteDecision(PromoteReason.STAMP_UNRESOLVABLE, lag)
    if lag.build_inputs_changed:
        return PromoteDecision(PromoteReason.BUILD_INPUTS_CHANGED, lag)
    if lag.landings_behind > policy.max_landings_behind:
        return PromoteDecision(PromoteReason.BEHIND, lag)
    return PromoteDecision(PromoteReason.WITHIN_LAG, lag)
