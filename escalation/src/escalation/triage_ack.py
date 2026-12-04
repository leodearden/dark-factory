"""The triage-ack freshness contract for pending escalations.

A rotation's ``stamp_triage`` ack covers a pending record while the record is
unchanged since the stamp (``updated_at`` not newer than ``triaged_at``) and
the stamp is younger than ``TRIAGE_ACK_STALENESS``.  Every malformed or
ambiguous stamp reads as not current, so the record is re-examined.

Two readers apply this one rule: skills/escalation-watcher-auto/SKILL.md
"Triage-ack freshness contract" (drain step 5) and
escalation/src/escalation/actionable_l1.py::actionable_l1s, which the
watcher launch check and the ``--level 1`` wait both call.
escalation/src/escalation/authority.py::CLAIM_TTL is this same window
(plans/decision-stream-prd.md §3 decision 4), so executor claims expire with it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Final

from shared.timestamps import parse_timestamp_or_warn

from escalation.models import Escalation

__all__ = ['TRIAGE_ACK_STALENESS', 'triage_ack_is_current']

TRIAGE_ACK_STALENESS: Final = timedelta(hours=6)


def triage_ack_is_current(esc: Escalation, *, now: datetime) -> bool:
    if now.tzinfo is None:
        raise ValueError(f'triage_ack_is_current needs a tz-aware now; got naive {now!r}')
    if not esc.triaged_at:
        return False
    triaged, triaged_ok = parse_timestamp_or_warn(
        esc.triaged_at,
        fallback=datetime.min.replace(tzinfo=UTC),
        context='triage_ack.triaged_at',
    )
    if not triaged_ok:
        return False
    if esc.updated_at:
        updated, updated_ok = parse_timestamp_or_warn(
            esc.updated_at,
            fallback=datetime.max.replace(tzinfo=UTC),
            context='triage_ack.updated_at',
        )
        if not updated_ok or updated > triaged:
            return False
    return timedelta(0) <= now - triaged < TRIAGE_ACK_STALENESS
