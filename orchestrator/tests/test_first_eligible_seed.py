"""Planning the one-time first-eligible seed: which evidence ages each task."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from orchestrator.eligibility_clock import SeededStamp, SeedSource
from orchestrator.event_store import EventStore, EventType
from orchestrator.first_eligible_seed import first_dispatch_reader, seed_stamps

T0 = datetime(2026, 10, 1, tzinfo=UTC)
DISPATCHED = ('in-progress', 'review', 'merge-deferred', 'blocked')


def _at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _task(tid: str, status: str, **extra: Any) -> dict[str, Any]:
    return {'id': tid, 'status': status, **extra}


def _no_events(task_id: str) -> datetime | None:
    return None


class TestSeedStamps:
    def test_a_pending_candidate_is_stamped_from_its_watchdog_anchor(self) -> None:
        stamps = seed_stamps({'A': _at(-3)}, [_task('A', 'pending')], _no_events)

        assert stamps == {'A': SeededStamp(_at(-3), SeedSource.ELIGIBILITY_ANCHOR)}

    def test_a_pending_task_without_an_anchor_is_not_stamped(self) -> None:
        assert seed_stamps({}, [_task('P', 'pending')], _no_events) == {}

    def test_a_deferred_task_is_never_stamped(self) -> None:
        stamps = seed_stamps(
            {'F': _at(-3)},
            [_task('F', 'deferred', updatedAt=_at(-1).isoformat())],
            lambda tid: _at(-2),
        )

        assert stamps == {}

    @pytest.mark.parametrize('status', DISPATCHED)
    def test_a_dispatched_task_is_stamped_from_its_first_dispatch_event(
        self, status: str,
    ) -> None:
        stamps = seed_stamps(
            {},
            [_task('D', status, updatedAt=_at(-1).isoformat())],
            lambda tid: _at(-5) if tid == 'D' else None,
        )

        assert stamps == {'D': SeededStamp(_at(-5), SeedSource.DISPATCH_EVENT)}

    @pytest.mark.parametrize('status', DISPATCHED)
    @pytest.mark.parametrize(('updated_at', 'expected'), [
        ('2026-10-01T04:00:00Z', datetime(2026, 10, 1, 4, tzinfo=UTC)),
        (
            '2026-10-01T06:00:00+02:00',
            datetime(2026, 10, 1, 6, tzinfo=timezone(timedelta(hours=2))),
        ),
        ('2026-10-01T04:00:00', datetime(2026, 10, 1, 4, tzinfo=UTC)),
    ])
    def test_a_dispatched_task_without_events_is_stamped_from_updated_at(
        self, status: str, updated_at: str, expected: datetime,
    ) -> None:
        stamps = seed_stamps({}, [_task('D', status, updatedAt=updated_at)], _no_events)

        assert stamps == {'D': SeededStamp(expected, SeedSource.UPDATED_AT)}
        assert stamps['D'].at.tzinfo is not None

    @pytest.mark.parametrize('extra', [{}, {'updatedAt': 'yesterday'}, {'updatedAt': 7}])
    def test_a_dispatched_task_with_no_usable_evidence_is_not_stamped(
        self, extra: dict[str, Any],
    ) -> None:
        assert seed_stamps({}, [_task('D', 'in-progress', **extra)], _no_events) == {}

    def test_a_dispatched_task_takes_the_dispatch_rule_over_its_anchor(self) -> None:
        stamps = seed_stamps(
            {'D': _at(-9)},
            [_task('D', 'in-progress', updatedAt=_at(-1).isoformat())],
            _no_events,
        )

        assert stamps == {'D': SeededStamp(_at(-1), SeedSource.UPDATED_AT)}

    def test_an_anchor_without_a_task_is_not_stamped(self) -> None:
        assert seed_stamps({'GONE': _at(-3)}, [], _no_events) == {}

    def test_a_task_without_an_id_is_skipped(self) -> None:
        stamps = seed_stamps(
            {'': _at(-3)},
            [{'status': 'pending'}, {'status': 'in-progress', 'updatedAt': _at(-1).isoformat()}],
            _no_events,
        )

        assert stamps == {}


def _event_store(tmp_path: Path, run_id: str) -> EventStore:
    return EventStore(tmp_path / 'runs.db', run_id)


def _first_timestamp(store: EventStore, event_type: EventType, task_id: str) -> datetime:
    rows = store.fetch_events_by_type_all_runs(event_type, task_id=task_id)
    return datetime.fromisoformat(rows[0]['timestamp'])


class TestFirstDispatchReader:
    def test_an_earlier_runs_task_started_beats_a_later_lock_acquired(
        self, tmp_path: Path,
    ) -> None:
        earlier = _event_store(tmp_path, 'run-1')
        earlier.emit(EventType.task_started, task_id='D')
        later = _event_store(tmp_path, 'run-2')
        later.emit(EventType.lock_acquired, task_id='D')

        answer = first_dispatch_reader(later)('D')

        assert answer == _first_timestamp(later, EventType.task_started, 'D')

    def test_an_earlier_lock_acquired_beats_a_later_task_started(
        self, tmp_path: Path,
    ) -> None:
        store = _event_store(tmp_path, 'run-1')
        store.emit(EventType.lock_acquired, task_id='D')
        store.emit(EventType.task_started, task_id='D')

        answer = first_dispatch_reader(store)('D')

        assert answer == _first_timestamp(store, EventType.lock_acquired, 'D')

    def test_a_task_with_no_events_answers_none(self, tmp_path: Path) -> None:
        assert first_dispatch_reader(_event_store(tmp_path, 'run-1'))('D') is None

    def test_another_tasks_events_are_ignored(self, tmp_path: Path) -> None:
        store = _event_store(tmp_path, 'run-1')
        store.emit(EventType.task_started, task_id='OTHER')
        store.emit(EventType.lock_acquired, task_id='OTHER')

        assert first_dispatch_reader(store)('D') is None

    def test_no_event_store_answers_none(self) -> None:
        read = first_dispatch_reader(None)

        assert read('D') is None
        assert read('E') is None
