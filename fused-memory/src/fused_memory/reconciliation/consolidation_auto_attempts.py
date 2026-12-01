"""The adjudicator flow's bounded retry: one attempt row per members key (PRD K4).

``plans/consolidation-adjudicator-prd.md`` K4, "Bounded retry". A ``proposed``
row cannot carry an outcome and each cycle's re-proposal is a new row, so the
attempts a set of members has used are counted on their own ledger row
(:func:`~fused_memory.reconciliation.consolidation_proposal.adjudication_attempt_key`),
which expires :data:`ATTEMPT_TTL` after its first attempt. At
:data:`ATTEMPT_LIMIT` it is exhausted, and stays so until it expires.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fused_memory.reconciliation.consolidation_auto import FlowReasonCode
from fused_memory.reconciliation.consolidation_proposal import (
    adjudication_attempt_key,
    row_expired,
)
from fused_memory.reconciliation.recon_ledger import (
    ReconLedgerRecord,
    ReconLedgerStore,
    nonnegative_int_from_payload,
)

__all__ = ['ATTEMPT_LIMIT', 'ATTEMPT_TTL', 'Attempts', 'count_attempt', 'read_attempts']

logger = logging.getLogger(__name__)

ATTEMPT_LIMIT = 3
ATTEMPT_TTL = timedelta(days=7)

_COUNTING = 'counting'
_EXHAUSTED = 'exhausted'
#: Never stored, so a first write loses to a concurrent insert.
_NO_ROW = '(no row)'


@dataclass(frozen=True)
class Attempts:
    """How many attempts one set of members has used, and the code of the latest."""

    count: int
    code: FlowReasonCode
    exhausted: bool


async def read_attempts(
    ledger: ReconLedgerStore, project_id: str, members_key: str, *, now: datetime,
) -> Attempts | None:
    """The live attempt count for *members_key*; ``None`` when there is none or it expired."""
    stored = await ledger.get_by_identity(**adjudication_attempt_key(project_id, members_key))
    return _live(stored, now)


async def count_attempt(
    ledger: ReconLedgerStore,
    project_id: str,
    members_key: str,
    code: FlowReasonCode,
    *,
    now: datetime,
) -> Attempts | None:
    """Count one more attempt under *code*; an exhausted row is returned unchanged.

    A compare-and-set on the state the row was read in. ``None`` when a
    concurrent writer moved the row first: the attempt was not counted.
    """
    key = adjudication_attempt_key(project_id, members_key)
    stored = await ledger.get_by_identity(**key)
    live = _live(stored, now)
    if live is not None and live.exhausted:
        return live
    count = 1 if live is None else live.count + 1
    attempts = Attempts(count=count, code=code, exhausted=count >= ATTEMPT_LIMIT)
    if live is None or stored is None:
        first = now.astimezone(UTC)
        created_at, expires_at = first.isoformat(), (first + ATTEMPT_TTL).isoformat()
    else:
        created_at, expires_at = stored.created_at, stored.expires_at
    record = ReconLedgerRecord(
        **key,
        payload_json=json.dumps({'count': count, 'code': code.value}),
        state=_EXHAUSTED if attempts.exhausted else _COUNTING,
        created_at=created_at,
        expires_at=expires_at,
    )
    if not await ledger.upsert_if_state(
        record, existing_state=_NO_ROW if stored is None else stored.state,
    ):
        logger.warning(
            'consolidation attempts: a concurrent write moved the attempt row of %s; not counted',
            members_key,
            extra={'project_id': project_id, 'members_key': members_key},
        )
        return None
    return attempts


def _live(stored: ReconLedgerRecord | None, now: datetime) -> Attempts | None:
    """The attempts *stored* holds while it is live.

    Every attempt row is written with an expiry, so, unlike a proposal row,
    one without an expiry is not live.
    """
    if stored is None or stored.expires_at is None or row_expired(stored, now):
        return None
    return _decode(stored)


def _decode(row: ReconLedgerRecord) -> Attempts | None:
    """The row's attempts; ``None``, logged, for a row this module would not have written."""
    try:
        payload = json.loads(row.payload_json)
        count = nonnegative_int_from_payload(payload, 'count')
        code = FlowReasonCode(payload.get('code') if isinstance(payload, dict) else None)
        if count < 1 or row.state not in (_COUNTING, _EXHAUSTED):
            raise ValueError(f'count {count} in state {row.state!r}')
    except ValueError as exc:
        logger.warning(
            'consolidation attempts: the attempt row of %s does not decode, counting afresh: %s',
            row.flag_type, exc,
            extra={'project_id': row.project_id, 'members_key': row.flag_type},
        )
        return None
    return Attempts(count=count, code=code, exhausted=row.state == _EXHAUSTED)
