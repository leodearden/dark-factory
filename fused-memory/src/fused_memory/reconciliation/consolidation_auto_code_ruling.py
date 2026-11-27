"""K4 step 1 of the adjudicator flow: what code alone decides about one proposal.

``plans/consolidation-adjudicator-prd.md`` K1 and K4: the predicate, the
repairs, the keep rule, the size rule and the refuse class, in that order, over
facts the caller has already read. Pure: no store, no clock, no model. What is
left after code has ruled is what the adjudicator is asked.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from fused_memory.reconciliation.consolidation_adjudicator import Hazard, keep_rule_holds
from fused_memory.reconciliation.consolidation_auto import (
    REASON_CODE_CLASSES,
    UNREADABLE,
    AutoOutcome,
    AutoProposal,
    AutoReason,
    AutoReasonCode,
    AutoVerdict,
    FlowReasonCode,
    ReasonCodeClass,
    evaluate_auto_predicate,
    is_incumbent,
    shared_category,
)

if TYPE_CHECKING:
    from fused_memory.config.schema import ConsolidationAutoConfig

__all__ = ['CodeRuling', 'RulingCode', 'RulingKind', 'rule_by_code']


class RulingKind(StrEnum):
    NOOP = 'noop'
    RETRY = 'retry'
    REFUSE = 'refuse'
    ADJUDICATE = 'adjudicate'


RulingCode = AutoReasonCode | FlowReasonCode

#: Codes that say the store is wrong rather than the proposal (K1).
STORE_INCONSISTENT_CODES: frozenset[AutoReasonCode] = frozenset({
    AutoReasonCode.multiple_canonicals,
    AutoReasonCode.canonical_count_contradicted,
})

#: The repair codes whose subjects are dropped; the fourth, the category, is replaced.
_DROPPING_REPAIRS: tuple[AutoReasonCode, ...] = (
    AutoReasonCode.member_not_found,
    AutoReasonCode.member_different_topic,
    AutoReasonCode.member_already_canonical,
)

#: Dropped members that may carry another topic, and so are shown as excluded.
_ELSEWHERE_REPAIRS: frozenset[AutoReasonCode] = frozenset({
    AutoReasonCode.member_different_topic,
    AutoReasonCode.member_already_canonical,
})

Members = Mapping[str, Any]


def _frozen(repaired: Mapping[str, Sequence[str]]) -> Mapping[str, tuple[str, ...]]:
    return MappingProxyType({code: tuple(ids) for code, ids in repaired.items()})


@dataclass(frozen=True)
class CodeRuling:
    """Code's answer for one proposal.

    ``verdict`` is the predicate's verdict that decided ``kind``: over the
    repaired proposal when anything was repaired. ``codes`` name a RETRY or a
    REFUSE; ``shown_ids`` and ``hazards`` are what an ADJUDICATE ruling puts in
    front of the adjudicator. ``proposed`` counts the named members less this
    topic's incumbents, the keep rule's denominator.
    """

    kind: RulingKind
    verdict: AutoVerdict
    category: str
    proposed: int
    codes: tuple[RulingCode, ...] = ()
    repaired: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _frozen({}), hash=False)
    excluded: tuple[tuple[str, str], ...] = ()
    shown_ids: tuple[str, ...] = ()
    hazards: tuple[Hazard, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'repaired', _frozen(self.repaired))

    @property
    def store_inconsistent(self) -> bool:
        return any(code in STORE_INCONSISTENT_CODES for code in self.codes)


@dataclass(frozen=True)
class _Repair:
    proposal: AutoProposal
    repaired: Mapping[str, tuple[str, ...]]
    excluded: tuple[tuple[str, str], ...]


def rule_by_code(
    proposal: AutoProposal,
    *,
    members: Members,
    canonical_count: int | None,
    open_gate_id: str | None,
    existing_canonical_slugs: Sequence[str],
    config: ConsolidationAutoConfig,
    member_min: int,
    member_max: int,
) -> CodeRuling:
    """K4 step 1 over caller-read facts: NOOP, RETRY, REFUSE, or ADJUDICATE.

    The retry class is checked before any repair: a read that did not answer
    leaves the facts incomplete, and incomplete facts decide nothing.
    """
    judge = functools.partial(
        evaluate_auto_predicate,
        members=members,
        canonical_count=canonical_count,
        open_gate_id=open_gate_id,
        existing_canonical_slugs=existing_canonical_slugs,
        config=config,
    )
    first = judge(proposal)
    proposed = sum(not is_incumbent(members.get(i), proposal.topic) for i in proposal.member_ids)
    if first.outcome is AutoOutcome.NOOP:
        return CodeRuling(RulingKind.NOOP, first, category=proposal.category, proposed=proposed)
    retry = _codes_of_class(first, ReasonCodeClass.RETRY)
    if retry:
        return CodeRuling(
            RulingKind.RETRY, first, category=proposal.category, proposed=proposed, codes=retry,
        )
    repair = _repair(proposal, first, members)
    verdict = judge(repair.proposal) if repair.repaired else first
    return _rule_repaired(
        repair, verdict, members=members, proposed=proposed,
        member_min=member_min, member_max=member_max,
    )


def _codes_of_class(verdict: AutoVerdict, decided_by: ReasonCodeClass) -> tuple[AutoReasonCode, ...]:
    """The distinct codes of *verdict* that *decided_by* decides, in order."""
    codes = (r.code for r in verdict.reasons if REASON_CODE_CLASSES[r.code] is decided_by)
    return tuple(dict.fromkeys(codes))


def _repair(proposal: AutoProposal, verdict: AutoVerdict, members: Members) -> _Repair:
    """Drop every repairable member, then take the category the rest share (K1 repair)."""
    dropped: dict[str, list[str]] = {}
    for reason in verdict.reasons:
        if reason.code in _DROPPING_REPAIRS:
            ids = dropped.setdefault(reason.code.value, [])
            ids.extend(i for i in reason.ids if i not in ids)
    gone = {member_id for ids in dropped.values() for member_id in ids}
    narrowed = AutoProposal(
        topic=proposal.topic,
        member_ids=tuple(i for i in proposal.member_ids if i not in gone),
        category=proposal.category,
    )
    category = shared_category(narrowed, members)
    repaired = dict(dropped)
    if category is not None and category != proposal.category:
        repaired[AutoReasonCode.proposal_category_mismatch.value] = list(_shown(narrowed, members))
        narrowed = AutoProposal(
            topic=narrowed.topic, member_ids=narrowed.member_ids, category=category,
        )
    return _Repair(
        proposal=narrowed,
        repaired=_frozen(repaired),
        excluded=_excluded(verdict, members),
    )


def _excluded(verdict: AutoVerdict, members: Members) -> tuple[tuple[str, str], ...]:
    """``(id, topic)`` of each dropped member that belongs to another topic."""
    excluded: dict[str, str] = {}
    for reason in verdict.reasons:
        if reason.code not in _ELSEWHERE_REPAIRS:
            continue
        for member_id in reason.ids:
            topic = _topic(members.get(member_id))
            if topic is not None:
                excluded.setdefault(member_id, topic)
    return tuple(excluded.items())


def _topic(record: object) -> str | None:
    if record is UNREADABLE or not isinstance(record, Mapping):
        return None
    metadata = record.get('metadata')
    topic = metadata.get('topic') if isinstance(metadata, Mapping) else None
    return topic if isinstance(topic, str) else None


def _shown(proposal: AutoProposal, members: Members) -> tuple[str, ...]:
    """The members an adjudicator would judge: every named one but this topic's incumbent."""
    return tuple(i for i in proposal.member_ids if not is_incumbent(members.get(i), proposal.topic))


def _rule_repaired(
    repair: _Repair,
    verdict: AutoVerdict,
    *,
    members: Members,
    proposed: int,
    member_min: int,
    member_max: int,
) -> CodeRuling:
    """The keep rule, the size rule and the refuse class over the repaired proposal."""
    shown = _shown(repair.proposal, members)
    ruling: Callable[..., CodeRuling] = functools.partial(
        CodeRuling,
        verdict=verdict,
        category=repair.proposal.category,
        proposed=proposed,
        repaired=repair.repaired,
        excluded=repair.excluded,
    )
    if not keep_rule_holds(len(shown), proposed, member_min=member_min):
        return ruling(RulingKind.REFUSE, codes=(FlowReasonCode.too_few_members_after_repair,))
    if len(shown) > member_max:
        return ruling(RulingKind.REFUSE, codes=(FlowReasonCode.too_many_members_to_adjudicate,))
    _require_none(verdict.reasons, ReasonCodeClass.REPAIR, 'survived the repair')
    refuse = _codes_of_class(verdict, ReasonCodeClass.REFUSE)
    if refuse:
        return ruling(RulingKind.REFUSE, codes=refuse)
    if verdict.outcome is AutoOutcome.NOOP:
        return ruling(RulingKind.NOOP)
    if verdict.outcome is AutoOutcome.FAIL:
        _require_only(verdict.reasons, ReasonCodeClass.ADJUDICATOR, 'reached the adjudicator')
    return ruling(RulingKind.ADJUDICATE, shown_ids=shown, hazards=_hazards(verdict))


def _require_none(reasons: Sequence[AutoReason], decided_by: ReasonCodeClass, what: str) -> None:
    _raise_for([r for r in reasons if REASON_CODE_CLASSES[r.code] is decided_by], what)


def _require_only(reasons: Sequence[AutoReason], decided_by: ReasonCodeClass, what: str) -> None:
    _raise_for([r for r in reasons if REASON_CODE_CLASSES[r.code] is not decided_by], what)


def _raise_for(offenders: Sequence[AutoReason], what: str) -> None:
    """Raise naming each offending reason's code, class and subjects (heuristic 10)."""
    if offenders:
        named = '; '.join(
            f'{r.code.value} ({REASON_CODE_CLASSES[r.code].value}) for '
            f'{", ".join(r.ids) or "the topic"}'
            for r in offenders
        )
        raise ValueError(f'a reason {what}: {named}')


def _hazards(verdict: AutoVerdict) -> tuple[Hazard, ...]:
    """One :class:`Hazard` per adjudicator-class reason subject."""
    return tuple(
        Hazard(code=reason.code, subject_id=member_id)
        for reason in verdict.reasons
        if REASON_CODE_CLASSES[reason.code] is ReasonCodeClass.ADJUDICATOR
        for member_id in reason.ids
    )
