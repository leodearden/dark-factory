"""Tests for escalation.triage_ack — the triage-ack freshness contract."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from escalation.models import Escalation
from escalation.triage_ack import TRIAGE_ACK_STALENESS, triage_ack_is_current

T = datetime(2026, 12, 2, 10, 4, 40, tzinfo=UTC)


def _l1(*, triaged_at: str | None, updated_at: str | None = None) -> Escalation:
    return Escalation(
        id='esc-1130-1',
        task_id='1130',
        agent_role='steward',
        severity='blocking',
        category='infra_issue',
        summary='sample L1',
        level=1,
        status='pending',
        triaged_at=triaged_at,
        updated_at=updated_at,
    )


def test_staleness_window_is_six_hours() -> None:
    assert timedelta(hours=6) == TRIAGE_ACK_STALENESS


def test_executor_claim_expires_with_the_triage_ack_window() -> None:
    from escalation.authority import CLAIM_TTL

    assert CLAIM_TTL is TRIAGE_ACK_STALENESS


@pytest.mark.parametrize('triaged_at', [None, ''])
def test_untriaged_record_is_not_current(triaged_at: str | None) -> None:
    esc = _l1(triaged_at=triaged_at)
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is False


def test_triaged_never_updated_within_window_is_current() -> None:
    esc = _l1(triaged_at=T.isoformat())
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is True


def test_updated_at_equal_to_triaged_at_is_current() -> None:
    esc = _l1(triaged_at=T.isoformat(), updated_at=T.isoformat())
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is True


def test_updated_after_triage_is_not_current() -> None:
    esc = _l1(
        triaged_at=T.isoformat(),
        updated_at=(T + timedelta(seconds=1)).isoformat(),
    )
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is False


def test_ack_just_inside_window_is_current() -> None:
    esc = _l1(triaged_at=T.isoformat())
    now = T + TRIAGE_ACK_STALENESS - timedelta(seconds=1)
    assert triage_ack_is_current(esc, now=now) is True


def test_ack_exactly_window_old_is_stale() -> None:
    esc = _l1(triaged_at=T.isoformat())
    assert triage_ack_is_current(esc, now=T + TRIAGE_ACK_STALENESS) is False


def test_triaged_after_now_is_not_current() -> None:
    esc = _l1(triaged_at=(T + timedelta(days=365)).isoformat())
    assert triage_ack_is_current(esc, now=T) is False
    assert triage_ack_is_current(esc, now=T + timedelta(days=360)) is False


def test_triaged_exactly_now_is_current() -> None:
    esc = _l1(triaged_at=T.isoformat())
    assert triage_ack_is_current(esc, now=T) is True


def test_unparseable_triaged_at_is_not_current() -> None:
    esc = _l1(triaged_at='not-a-time')
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is False


def test_unparseable_updated_at_is_not_current() -> None:
    esc = _l1(triaged_at=T.isoformat(), updated_at='not-a-time')
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is False


def test_naive_triaged_at_is_read_as_utc() -> None:
    esc = _l1(triaged_at='2026-12-02T10:04:40')
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is True


def test_offset_triaged_at_compares_against_utc_now() -> None:
    plus_one = timezone(timedelta(hours=1))
    triaged_local = T.astimezone(plus_one)
    assert triaged_local.isoformat().endswith('+01:00')
    esc = _l1(triaged_at=triaged_local.isoformat())
    assert triage_ack_is_current(esc, now=T + timedelta(hours=1)) is True
    assert triage_ack_is_current(esc, now=T + TRIAGE_ACK_STALENESS) is False


def test_naive_now_raises_value_error() -> None:
    esc = _l1(triaged_at=T.isoformat())
    with pytest.raises(ValueError, match='tz-aware'):
        triage_ack_is_current(esc, now=datetime(2026, 12, 2, 11, 4, 40))
