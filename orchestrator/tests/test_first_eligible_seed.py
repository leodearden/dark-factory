"""Planning the one-time first-eligible seed: which evidence ages each task."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from orchestrator.eligibility_clock import SeededStamp, SeedSource
from orchestrator.event_store import EventStore, EventType
from orchestrator.first_eligible_seed import first_dispatches, seed_stamps
from orchestrator.strict_event_reads import EventReadError

T0 = datetime(2026, 10, 1, tzinfo=UTC)
DISPATCH_PROVEN = ('in-progress', 'review', 'merge-deferred')
DISPATCHED = (*DISPATCH_PROVEN, 'blocked')


def _at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _task(tid: str, status: str, **extra: Any) -> dict[str, Any]:
    return {'id': tid, 'status': status, **extra}


class TestSeedStamps:
    def test_a_pending_candidate_is_stamped_from_its_watchdog_anchor(self) -> None:
        stamps = seed_stamps({'A': _at(-3)}, [_task('A', 'pending')], {})

        assert stamps == {'A': SeededStamp(_at(-3), SeedSource.ELIGIBILITY_ANCHOR)}

    def test_a_repended_task_is_stamped_from_a_first_dispatch_before_its_anchor(
        self,
    ) -> None:
        stamps = seed_stamps({'A': _at(-3)}, [_task('A', 'pending')], {'A': _at(-8)})

        assert stamps == {'A': SeededStamp(_at(-8), SeedSource.DISPATCH_EVENT)}

    def test_a_pending_task_is_stamped_from_an_anchor_before_its_first_dispatch(
        self,
    ) -> None:
        stamps = seed_stamps({'A': _at(-8)}, [_task('A', 'pending')], {'A': _at(-3)})

        assert stamps == {'A': SeededStamp(_at(-8), SeedSource.ELIGIBILITY_ANCHOR)}

    def test_the_anchor_wins_a_tie_with_the_first_dispatch(self) -> None:
        stamps = seed_stamps({'A': _at(-3)}, [_task('A', 'pending')], {'A': _at(-3)})

        assert stamps == {'A': SeededStamp(_at(-3), SeedSource.ELIGIBILITY_ANCHOR)}

    def test_a_pending_task_with_no_anchor_is_stamped_from_its_first_dispatch(
        self,
    ) -> None:
        stamps = seed_stamps({}, [_task('A', 'pending')], {'A': _at(-3)})

        assert stamps == {'A': SeededStamp(_at(-3), SeedSource.DISPATCH_EVENT)}

    def test_a_pending_task_without_an_anchor_or_a_dispatch_is_not_stamped(self) -> None:
        assert seed_stamps({}, [_task('P', 'pending')], {}) == {}

    def test_a_deferred_task_is_never_stamped(self) -> None:
        stamps = seed_stamps(
            {'F': _at(-3)},
            [_task('F', 'deferred', updatedAt=_at(-1).isoformat())],
            {'F': _at(-2)},
        )

        assert stamps == {}

    @pytest.mark.parametrize('status', DISPATCHED)
    def test_a_dispatched_task_is_stamped_from_its_first_dispatch_event(
        self, status: str,
    ) -> None:
        stamps = seed_stamps(
            {},
            [_task('D', status, updatedAt=_at(-1).isoformat())],
            {'D': _at(-5), 'OTHER': _at(-9)},
        )

        assert stamps == {'D': SeededStamp(_at(-5), SeedSource.DISPATCH_EVENT)}

    @pytest.mark.parametrize('status', DISPATCH_PROVEN)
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
        stamps = seed_stamps({}, [_task('D', status, updatedAt=updated_at)], {})

        assert stamps == {'D': SeededStamp(expected, SeedSource.UPDATED_AT)}
        assert stamps['D'].at.tzinfo is not None

    def test_a_blocked_task_without_events_is_not_stamped_from_updated_at(self) -> None:
        stamps = seed_stamps({}, [_task('B', 'blocked', updatedAt=_at(-1).isoformat())], {})

        assert stamps == {}

    @pytest.mark.parametrize('extra', [{}, {'updatedAt': 'yesterday'}, {'updatedAt': 7}])
    def test_a_dispatched_task_with_no_usable_evidence_is_not_stamped(
        self, extra: dict[str, Any],
    ) -> None:
        assert seed_stamps({}, [_task('D', 'in-progress', **extra)], {}) == {}

    def test_a_dispatched_task_takes_the_dispatch_rule_over_its_anchor(self) -> None:
        stamps = seed_stamps(
            {'D': _at(-9)},
            [_task('D', 'in-progress', updatedAt=_at(-1).isoformat())],
            {},
        )

        assert stamps == {'D': SeededStamp(_at(-1), SeedSource.UPDATED_AT)}

    def test_an_anchor_without_a_task_is_not_stamped(self) -> None:
        assert seed_stamps({'GONE': _at(-3)}, [], {'GONE': _at(-4)}) == {}

    def test_a_task_without_an_id_is_skipped(self) -> None:
        stamps = seed_stamps(
            {'': _at(-3)},
            [{'status': 'pending'}, {'status': 'in-progress', 'updatedAt': _at(-1).isoformat()}],
            {'': _at(-4)},
        )

        assert stamps == {}


def _event_store(tmp_path: Path, run_id: str) -> EventStore:
    return EventStore(tmp_path / 'runs.db', run_id)


def _first_timestamp(store: EventStore, event_type: EventType, task_id: str) -> datetime:
    rows = store.fetch_events_by_type_all_runs(event_type, task_id=task_id)
    return datetime.fromisoformat(rows[0]['timestamp'])


class TestFirstDispatches:
    def test_an_earlier_runs_task_started_beats_a_later_lock_acquired(
        self, tmp_path: Path,
    ) -> None:
        earlier = _event_store(tmp_path, 'run-1')
        earlier.emit(EventType.task_started, task_id='D')
        later = _event_store(tmp_path, 'run-2')
        later.emit(EventType.lock_acquired, task_id='D')

        answer = first_dispatches(later.db_path)

        assert answer == {'D': _first_timestamp(later, EventType.task_started, 'D')}

    def test_an_earlier_lock_acquired_beats_a_later_task_started(
        self, tmp_path: Path,
    ) -> None:
        store = _event_store(tmp_path, 'run-1')
        store.emit(EventType.lock_acquired, task_id='D')
        store.emit(EventType.task_started, task_id='D')

        answer = first_dispatches(store.db_path)

        assert answer == {'D': _first_timestamp(store, EventType.lock_acquired, 'D')}

    def test_each_task_maps_to_its_own_earliest_dispatch(self, tmp_path: Path) -> None:
        store = _event_store(tmp_path, 'run-1')
        store.emit(EventType.task_started, task_id='D')
        store.emit(EventType.lock_acquired, task_id='E')
        store.emit(EventType.lock_acquired, task_id='D')
        store.emit(EventType.task_started, task_id='E')

        assert first_dispatches(store.db_path) == {
            'D': _first_timestamp(store, EventType.task_started, 'D'),
            'E': _first_timestamp(store, EventType.lock_acquired, 'E'),
        }

    def test_a_task_with_no_events_is_absent(self, tmp_path: Path) -> None:
        store = _event_store(tmp_path, 'run-1')
        store.emit(EventType.task_started, task_id='OTHER')

        answer = first_dispatches(store.db_path)

        assert 'D' not in answer
        assert answer.keys() == {'OTHER'}

    def test_a_store_with_no_dispatch_events_answers_nothing(self, tmp_path: Path) -> None:
        store = _event_store(tmp_path, 'run-1')

        assert first_dispatches(store.db_path) == {}

    def test_a_missing_store_raises(self, tmp_path: Path) -> None:
        missing = tmp_path / 'runs.db'

        with pytest.raises(EventReadError, match='dispatch history'):
            first_dispatches(missing)
        assert not missing.exists()

    def test_a_store_without_an_events_table_raises(self, tmp_path: Path) -> None:
        schema_less = tmp_path / 'runs.db'
        with closing(sqlite3.connect(schema_less)) as conn:
            conn.execute('CREATE TABLE unrelated (x INTEGER)')

        with pytest.raises(EventReadError, match='dispatch history'):
            first_dispatches(schema_less)
