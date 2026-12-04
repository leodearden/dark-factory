"""The non-halting pause-detector trip gate: open-L1 dedup plus a streak cap.

Driven through the public surface only, against a real EscalationQueue and an
injected clock. The spec categories are already-registered ones unrelated to
any detector, which shows the gate is category-generic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from escalation.categories import UnregisteredEscalationCategory
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.trip_escalation import (
    TripEscalationGate,
    TripEscalationSpec,
    TripFiling,
    TripVerdict,
)

SENTINEL = '__t__'
STREAK_SENTINEL = '__t_streak__'
SPEC_CATEGORY = 'infra_issue'
FOREIGN_CATEGORY = 'risk_identified'
WINDOW = 3600.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def queue(tmp_path: Path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'esc')


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def gate(clock: FakeClock) -> TripEscalationGate:
    spec = TripEscalationSpec(
        sentinel=SENTINEL, streak_sentinel=STREAK_SENTINEL, category=SPEC_CATEGORY,
    )
    return TripEscalationGate(spec, time_provider=clock)


def _open_l1(queue: EscalationQueue, task_id: str, category: str = SPEC_CATEGORY) -> str:
    return queue.submit(Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='test-filer',
        severity='blocking',
        category=category,
        summary=f'{category} on {task_id}',
        level=1,
    ))


def _judge(gate: TripEscalationGate, queue: EscalationQueue) -> TripVerdict:
    return gate.judge(queue, streak_threshold=3, window_seconds=WINDOW)


def test_an_unregistered_category_is_refused_at_construction() -> None:
    with pytest.raises(UnregisteredEscalationCategory):
        TripEscalationSpec(
            sentinel=SENTINEL, streak_sentinel=STREAK_SENTINEL, category='not_a_category',
        )


def test_a_fresh_gate_files_the_trip(gate: TripEscalationGate, queue: EscalationQueue) -> None:
    verdict = _judge(gate, queue)

    assert verdict.filing is TripFiling.TRIP
    assert verdict.task_id == SENTINEL


def test_an_open_trip_l1_suppresses(gate: TripEscalationGate, queue: EscalationQueue) -> None:
    _open_l1(queue, SENTINEL)

    verdict = _judge(gate, queue)

    assert verdict.filing is TripFiling.SUPPRESSED
    assert verdict.task_id is None


def test_an_open_l1_of_another_category_does_not_suppress(
    gate: TripEscalationGate, queue: EscalationQueue,
) -> None:
    _open_l1(queue, SENTINEL, category=FOREIGN_CATEGORY)

    verdict = _judge(gate, queue)

    assert verdict.filing is TripFiling.TRIP
    assert verdict.task_id == SENTINEL


def test_the_threshold_suppressed_trip_files_one_streak(
    gate: TripEscalationGate, queue: EscalationQueue,
) -> None:
    _open_l1(queue, SENTINEL)

    first, second, third, fourth = (_judge(gate, queue) for _ in range(4))

    assert [first.filing, second.filing] == [TripFiling.SUPPRESSED] * 2
    assert third.filing is TripFiling.STREAK
    assert third.task_id == STREAK_SENTINEL
    assert third.suppressed_in_window == 3
    assert fourth.filing is TripFiling.SUPPRESSED
    assert fourth.task_id is None


def test_suppressions_under_a_resolved_record_do_not_count_toward_the_next(
    gate: TripEscalationGate, queue: EscalationQueue,
) -> None:
    first_record = _open_l1(queue, SENTINEL)
    for _ in range(2):
        _judge(gate, queue)
    assert queue.resolve(first_record, 'triaged') is not None

    trip = _judge(gate, queue)
    _open_l1(queue, SENTINEL)
    after = _judge(gate, queue)

    assert trip.filing is TripFiling.TRIP
    assert trip.suppressed_in_window == 0
    assert after.filing is TripFiling.SUPPRESSED
    assert after.suppressed_in_window == 1


def test_an_open_streak_l1_stops_further_streaks(
    gate: TripEscalationGate, queue: EscalationQueue, clock: FakeClock,
) -> None:
    _open_l1(queue, SENTINEL)
    _open_l1(queue, STREAK_SENTINEL)

    verdicts = [_judge(gate, queue) for _ in range(3)]
    clock.now += WINDOW + 1
    verdicts += [_judge(gate, queue) for _ in range(3)]

    assert {v.filing for v in verdicts} == {TripFiling.SUPPRESSED}
    assert verdicts[-1].suppressed_in_window == 3


def test_suppressed_trips_spaced_beyond_the_window_never_streak(
    gate: TripEscalationGate, queue: EscalationQueue, clock: FakeClock,
) -> None:
    _open_l1(queue, SENTINEL)

    verdicts = []
    for _ in range(6):
        verdicts.append(_judge(gate, queue))
        clock.now += WINDOW + 1

    assert {v.filing for v in verdicts} == {TripFiling.SUPPRESSED}


def test_a_non_positive_streak_threshold_is_refused(
    gate: TripEscalationGate, queue: EscalationQueue,
) -> None:
    with pytest.raises(ValueError, match='streak_threshold'):
        gate.judge(queue, streak_threshold=0, window_seconds=WINDOW)
