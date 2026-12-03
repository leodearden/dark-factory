"""The run loop's wait for a general run slot while calls wait on the allowance reserve.

plans/allowance-reserve-by-account-prd.md §6.4 and open question 8 (task
10431). A task whose agent call waits on the reserve keeps its run slot, so a
long reserve wait can leave the loop with no slot for work the reserve would
admit. A wait is recorded once it lasts more than :data:`RECORD_AFTER` with a
reserve waiter seen, and escalated at :data:`ESCALATE_AFTER`, keyed on the
protected window so a window has at most one open escalation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum

from escalation.categories import EscalationCategory
from escalation.models import Escalation

__all__ = [
    'ESCALATE_AFTER',
    'RECORD_AFTER',
    'SLOT_WAIT_ROLE',
    'SLOT_WAIT_SENTINEL',
    'SlotWait',
    'SlotWaitOutcome',
    'slot_wait_escalation',
    'slot_wait_event_data',
    'slot_wait_root_cause',
]

RECORD_AFTER = timedelta(minutes=1)
ESCALATE_AFTER = timedelta(hours=2)
SLOT_WAIT_SENTINEL = 'reserve-slot-wait'
SLOT_WAIT_ROLE = 'orchestrator-reserve-slot-wait'


class SlotWaitOutcome(StrEnum):
    """How a wait ended: at the first tick with a general slot free."""

    STARTED = 'started'
    PUT_BACK = 'put_back'
    NOTHING_PICKED = 'nothing_picked'


@dataclass(frozen=True)
class SlotWait:
    """A wait for a general run slot: when it began, and the most reserve waiters seen during it."""

    started_at: datetime
    reserve_waiters: int
    escalated: bool = False

    def observed(self, waiters: int) -> SlotWait:
        return replace(self, reserve_waiters=max(self.reserve_waiters, waiters))

    def escalated_now(self) -> SlotWait:
        return replace(self, escalated=True)

    def waited(self, now: datetime) -> timedelta:
        return now - self.started_at

    def recordable(self, now: datetime) -> bool:
        return self.reserve_waiters > 0 and self.waited(now) > RECORD_AFTER

    def escalation_due(self, now: datetime) -> bool:
        return not self.escalated and self.reserve_waiters > 0 and self.waited(now) >= ESCALATE_AFTER


def slot_wait_event_data(
    wait: SlotWait, now: datetime, *, slots: int, tier: str | None, outcome: SlotWaitOutcome,
) -> dict[str, object]:
    """The ``reserve_slot_wait`` event's data (event_store.py::EventType)."""
    return {
        'waited_secs': round(wait.waited(now).total_seconds()),
        'reserve_waiters': wait.reserve_waiters,
        'slots': slots,
        'tier': tier,
        'outcome': outcome.value,
    }


def slot_wait_root_cause(project_id: str, release_at: datetime) -> str:
    """The escalation's key: one per project and protected window."""
    return f'reserve_slot_wait:{project_id}:{release_at.isoformat()}'


def slot_wait_escalation(
    *,
    escalation_id: str,
    project_id: str,
    waiting: int,
    slots: int,
    waited: timedelta,
    release_at: datetime,
    filing_claimant_run_id: str | None,
) -> Escalation:
    """The born-at-L2 escalation for a slot wait that reached :data:`ESCALATE_AFTER`."""
    hours = waited.total_seconds() / 3600
    return Escalation(
        id=escalation_id,
        task_id=SLOT_WAIT_SENTINEL,
        agent_role=SLOT_WAIT_ROLE,
        severity='blocking',
        level=2,
        category=EscalationCategory.LIMIT_EXHAUSTED,
        root_cause=slot_wait_root_cause(project_id, release_at),
        summary=(
            f'{project_id}: no run slot free for {hours:.1f}h while {waiting} call(s) '
            f'wait on the allowance reserve until {release_at.isoformat()}'
        )[:200],
        detail=(
            f'In project {project_id}, up to {waiting} of this orchestrator\'s agent '
            f'calls wait on the allowance reserve, each holding its task\'s run slot, '
            f'and none of its {slots} general run slot(s) has been free for '
            f'{hours:.1f}h. Every other account is capped, and the reserve admits '
            f'only its protected tiers until {release_at.isoformat()}, so these '
            f'slots stay held until then or until another account reopens; work the '
            f'reserve would admit cannot start meanwhile.\n\n'
            f'Options: wait for the release; pin or raise the tier of the waiting '
            f'tasks if they matter now; or stop them to free their slots. At '
            f'most one of these escalations is open per protected window.'
        ),
        suggested_action='review_reserve_slot_wait',
        filing_claimant_run_id=filing_claimant_run_id,
    )
