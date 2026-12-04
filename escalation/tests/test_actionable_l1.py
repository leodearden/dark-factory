"""Tests for escalation.actionable_l1 — the one "actionable L1" rule."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from escalation.actionable_l1 import actionable_l1s
from escalation.models import Escalation
from escalation.triage_ack import TRIAGE_ACK_STALENESS

T = datetime(2026, 12, 2, 10, 4, 40, tzinfo=UTC)
ONE_HOUR_LATER = T + timedelta(hours=1)


def _esc(esc_id: str, *, level: int, **fields: object) -> Escalation:
    base = Escalation(
        id=esc_id,
        task_id='1130',
        agent_role='steward',
        severity='blocking',
        category='infra_issue',
        summary=f'sample {esc_id}',
        level=level,
    )
    return replace(base, **fields)


def _l1(esc_id: str, **fields: object) -> Escalation:
    return _esc(esc_id, level=1, **fields)


def _l2(esc_id: str, members: list[str], status: str = 'pending') -> Escalation:
    return _esc(esc_id, level=2, members=members, status=status)


def _triaged(esc_id: str, *, updated_at: str | None = None) -> Escalation:
    return _l1(esc_id, triaged_at=T.isoformat(), updated_at=updated_at)


@pytest.mark.parametrize(
    ('records', 'now', 'expected'),
    [
        pytest.param([_l1('esc-a')], ONE_HOUR_LATER, ['esc-a'], id='untriaged-pending-l1'),
        pytest.param(
            [_l1('esc-a'), _l2('esc-l2', ['esc-a'])], ONE_HOUR_LATER, [],
            id='member-of-pending-l2',
        ),
        pytest.param(
            [_l1('esc-a'), _l2('esc-l2', ['esc-a'], status='resolved')], ONE_HOUR_LATER, ['esc-a'],
            id='member-of-resolved-l2-only',
        ),
        pytest.param(
            [_l1('esc-a'), _l2('esc-l2', ['esc-a'], status='dismissed')], ONE_HOUR_LATER, ['esc-a'],
            id='member-of-dismissed-l2-only',
        ),
        pytest.param([_triaged('esc-a')], ONE_HOUR_LATER, [], id='triaged-unchanged-fresh'),
        pytest.param(
            [_triaged('esc-a', updated_at=(T + timedelta(seconds=1)).isoformat())],
            ONE_HOUR_LATER, ['esc-a'],
            id='updated-after-triage',
        ),
        pytest.param(
            [_triaged('esc-a')], T + TRIAGE_ACK_STALENESS, ['esc-a'],
            id='stamp-exactly-window-old',
        ),
        pytest.param([_l1('esc-a', status='resolved')], ONE_HOUR_LATER, [], id='non-pending-l1'),
        pytest.param([_esc('esc-l0', level=0)], ONE_HOUR_LATER, [], id='l0-never-returned'),
        pytest.param([_l2('esc-l2', [])], ONE_HOUR_LATER, [], id='l2-never-returned'),
        pytest.param(
            [
                _l1('esc-open'),
                _l1('esc-covered'),
                _l2('esc-l2', ['esc-covered']),
                _triaged('esc-acked'),
                _triaged('esc-changed', updated_at=(T + timedelta(minutes=5)).isoformat()),
                _l1('esc-closed', status='resolved'),
                _l1('esc-orphan'),
                _l2('esc-l2-done', ['esc-orphan'], status='resolved'),
                _esc('esc-l0', level=0),
            ],
            ONE_HOUR_LATER,
            ['esc-open', 'esc-changed', 'esc-orphan'],
            id='mixed-set',
        ),
    ],
)
def test_actionable_l1s_returns_exactly_the_actionable_ids(
    records: list[Escalation], now: datetime, expected: list[str],
) -> None:
    assert [esc.id for esc in actionable_l1s(records, now=now)] == expected


def test_coverage_is_computed_over_the_whole_one_shot_input() -> None:
    def one_shot() -> Iterator[Escalation]:
        yield _l1('esc-a')
        yield _l2('esc-l2', ['esc-a'])

    assert actionable_l1s(one_shot(), now=ONE_HOUR_LATER) == ()


def test_naive_now_raises_even_when_nothing_is_queued() -> None:
    naive = datetime(2026, 12, 2, 10, 4, 40)
    with pytest.raises(ValueError, match=r'naive.*2026, 12, 2, 10, 4, 40'):
        actionable_l1s([], now=naive)
