"""The run loop's wait for a slot while callers wait on the allowance reserve (task 10431).

plans/allowance-reserve-by-account-prd.md §6.4 and open question 8: a wait is
recorded once it outlasts a minute with a reserve waiter seen, and escalated
once, at two hours.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from orchestrator.reserve_slot_wait import (
    ESCALATE_AFTER,
    RECORD_AFTER,
    SlotWait,
    slot_wait_root_cause,
)

T0 = datetime(2026, 11, 11, 12, tzinfo=UTC)
RELEASE_AT = datetime(2026, 11, 15, 9, tzinfo=UTC)


def _wait(*waiters: int) -> SlotWait:
    wait = SlotWait(started_at=T0, reserve_waiters=0)
    for count in waiters:
        wait = wait.observed(count)
    return wait


class TestSlotWait:
    def test_it_keeps_the_most_reserve_waiters_it_observed(self) -> None:
        assert _wait(1, 3, 2, 0).reserve_waiters == 3

    def test_it_is_recordable_after_a_minute_with_a_waiter_seen(self) -> None:
        assert timedelta(minutes=1) == RECORD_AFTER
        assert _wait(1).recordable(T0 + RECORD_AFTER + timedelta(seconds=1))

    def test_a_minute_exactly_is_not_recordable(self) -> None:
        assert not _wait(1).recordable(T0 + RECORD_AFTER)

    def test_a_wait_with_no_reserve_waiter_seen_is_never_recordable(self) -> None:
        assert not _wait(0, 0).recordable(T0 + timedelta(hours=3))

    def test_an_escalation_is_due_at_two_hours_with_a_waiter_seen(self) -> None:
        assert timedelta(hours=2) == ESCALATE_AFTER
        assert not _wait(1).escalation_due(T0 + ESCALATE_AFTER - timedelta(seconds=1))
        assert _wait(1).escalation_due(T0 + ESCALATE_AFTER)
        assert not _wait(0).escalation_due(T0 + timedelta(hours=3))

    def test_an_escalated_wait_is_not_due_again(self) -> None:
        escalated = _wait(1).escalated_now()

        assert escalated.escalated
        assert not escalated.escalation_due(T0 + timedelta(hours=5))
        assert escalated.observed(2).escalated


class TestRootCause:
    def test_one_protected_window_shares_one_root_cause(self) -> None:
        assert slot_wait_root_cause('p', RELEASE_AT) == slot_wait_root_cause('p', RELEASE_AT)

    def test_another_window_or_project_has_another(self) -> None:
        root_cause = slot_wait_root_cause('p', RELEASE_AT)

        assert root_cause != slot_wait_root_cause('p', RELEASE_AT + timedelta(days=7))
        assert root_cause != slot_wait_root_cause('q', RELEASE_AT)
        assert 'p' in root_cause and RELEASE_AT.isoformat() in root_cause
