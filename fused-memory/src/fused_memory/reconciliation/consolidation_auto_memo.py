"""The adjudicator flow's memo: one cycle's index of original decisions (PRD K4, "Memo").

``plans/consolidation-adjudicator-prd.md`` K4. Once per cycle the executor
indexes the project's unexpired proposal rows decided in the last
``memo_days``: adjudications by context key, code refusals by members key and
codes, reverts by members key. Only ORIGINAL decisions are indexed, and a row
carries two markers of what it copied: ``adjudication_reused_from`` when its
adjudication came from the memo, ``reused_from`` when its decision did. An
adjudication is indexed unless it was reused; a refusal or revert unless the
decision was. A copy therefore never extends a memo.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType

from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    ProposalOutcome,
    ProposalRef,
    ProposalState,
    outcome_from_record,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore

__all__ = ['MEMO_STATES', 'MemoEntry', 'MemoIndex', 'build_memo_index', 'load_memo_index']

logger = logging.getLogger(__name__)

#: Every state a decision the memo may reuse is recorded in.
MEMO_STATES: tuple[ProposalState, ...] = (
    ProposalState.ADDRESSED,
    ProposalState.DRY_RUN,
    ProposalState.REFUSED,
    ProposalState.REVERTED,
    ProposalState.DROPPED,
    ProposalState.UNRESOLVED,
)


@dataclass(frozen=True)
class MemoEntry:
    """One original decision: the row it is on, and what it recorded."""

    ref: ProposalRef
    outcome: ProposalOutcome


RefusalKey = tuple[str, frozenset[str]]


@dataclass(frozen=True)
class MemoIndex:
    """Lookups over one cycle's original decisions; the newest decision per key wins."""

    adjudications: Mapping[str, MemoEntry]
    refusals: Mapping[RefusalKey, MemoEntry]
    reverts: Mapping[str, MemoEntry]

    @classmethod
    def empty(cls) -> MemoIndex:
        return cls(
            adjudications=MappingProxyType({}),
            refusals=MappingProxyType({}),
            reverts=MappingProxyType({}),
        )

    def adjudication(self, context_key: str) -> MemoEntry | None:
        return self.adjudications.get(context_key)

    def refusal(self, members_key: str, codes: Iterable[str]) -> MemoEntry | None:
        """The refusal of the same members for the same codes, in any order."""
        return self.refusals.get((members_key, frozenset(str(code) for code in codes)))

    def revert(self, members_key: str) -> MemoEntry | None:
        return self.reverts.get(members_key)


async def load_memo_index(
    ledger: ReconLedgerStore, project_id: str, *, now: datetime, memo_days: int,
) -> MemoIndex:
    """Read every decided proposal row of *project_id* and index the originals."""
    rows: list[ReconLedgerRecord] = []
    for state in MEMO_STATES:
        rows += await ledger.list_by_kind(project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, state.value)
    return build_memo_index(rows, now=now, memo_days=memo_days)


def build_memo_index(
    rows: Sequence[ReconLedgerRecord], *, now: datetime, memo_days: int,
) -> MemoIndex:
    """Index the unexpired original decisions among *rows* made within *memo_days* of *now*."""
    adjudications: dict[str, MemoEntry] = {}
    refusals: dict[RefusalKey, MemoEntry] = {}
    reverts: dict[str, MemoEntry] = {}
    since = now - timedelta(days=memo_days)
    for acted, members_key, entry in sorted(_keyed_decisions(rows, now=now), key=lambda o: o[0]):
        if acted < since:
            continue
        outcome = entry.outcome
        if outcome.adjudication is not None and outcome.adjudication_reused_from is None:
            adjudications[outcome.adjudication.context_key] = entry
        if outcome.reused_from is not None:
            continue
        if outcome.state is ProposalState.REFUSED:
            refusals[(members_key, frozenset(outcome.reason_codes))] = entry
        if outcome.state is ProposalState.REVERTED:
            reverts[members_key] = entry
    return MemoIndex(
        adjudications=MappingProxyType(adjudications),
        refusals=MappingProxyType(refusals),
        reverts=MappingProxyType(reverts),
    )


def _keyed_decisions(
    rows: Iterable[ReconLedgerRecord], *, now: datetime,
) -> Iterator[tuple[datetime, str, MemoEntry]]:
    """``(acted_at, members_key, entry)`` per unexpired, decodable row with a members key."""
    for row in rows:
        if _expired(row, now):
            continue
        decoded = _decode(row)
        if decoded is None:
            continue
        acted, outcome = decoded
        if outcome.members_key is not None:
            yield acted, outcome.members_key, MemoEntry(ref=ProposalRef.from_record(row), outcome=outcome)


def _expired(row: ReconLedgerRecord, now: datetime) -> bool:
    if row.expires_at is None:
        return False
    try:
        return datetime.fromisoformat(row.expires_at) <= now
    except ValueError:
        return True


def _decode(row: ReconLedgerRecord) -> tuple[datetime, ProposalOutcome] | None:
    """The row's outcome and when it was acted on; ``None``, logged, when either does not decode."""
    try:
        outcome = outcome_from_record(row)
        if outcome is None:
            return None
        acted = datetime.fromisoformat(outcome.acted_at)
        if acted.utcoffset() is None:
            raise ValueError(f'acted_at {outcome.acted_at!r} is naive')
    except ValueError as exc:
        logger.warning(
            'consolidation memo: skipping %s/%s/%s; its outcome does not decode: %s',
            row.record_kind, row.flag_type, row.run_id, exc,
            extra={'project_id': row.project_id, 'topic': row.flag_type},
        )
        return None
    return acted, outcome
