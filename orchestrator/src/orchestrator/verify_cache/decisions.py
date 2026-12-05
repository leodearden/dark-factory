"""A unit's cache decision as every tier carries it, and how a decided unit settles once its leg ran or replayed."""

from __future__ import annotations

from dataclasses import dataclass

from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.policy import CacheDecision, Decision
from orchestrator.verify_evidence import GREEN_OUTCOMES, UnitOutcome


@dataclass(frozen=True)
class UnitDecision:
    """One unit's key (None when it has none) and its decision."""

    key: UnitKey | None
    decision: CacheDecision


def settled_outcome(decision: CacheDecision, ran: UnitOutcome | None) -> tuple[UnitOutcome, int | None]:
    """A unit's outcome from its decision and how it ran (None: it did not run, so it replayed)."""
    evidence = None if decision.entry is None else decision.entry.evidence_event_id
    if ran is None:
        return UnitOutcome.CACHE_HIT, evidence
    green = ran in GREEN_OUTCOMES
    if decision.decision is Decision.WOULD_HIT:
        return (UnitOutcome.WOULD_HIT if green else UnitOutcome.RAN_RED), evidence
    if decision.decision in (Decision.UNAVAILABLE, Decision.DISABLED):
        return (UnitOutcome.UNAVAILABLE if green else UnitOutcome.RAN_RED), None
    return (UnitOutcome.RAN_GREEN if green else UnitOutcome.RAN_RED), None
