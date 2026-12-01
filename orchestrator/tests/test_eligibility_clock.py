"""The durable eligibility clock: one wall-clock anchor per dispatch candidate."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Mapping, MutableMapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from orchestrator.eligibility_clock import (
    EligibilityClock,
    EligibilityClockStore,
    FirstEligibleAlreadySeeded,
    FirstEligibleRow,
    SeededStamp,
    SeedSource,
)

ROOT = '/proj'
T0 = datetime(2026, 10, 1, tzinfo=UTC)


def _at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _store(tmp_path: Path) -> EligibilityClockStore:
    return EligibilityClockStore(tmp_path / 'scheduler_eligibility.db')


class _BrokenWritesStore(EligibilityClockStore):
    def stamp(self, project_root: str, anchors: Mapping[str, datetime]) -> None:
        raise sqlite3.OperationalError('disk I/O error')

    def forget(self, project_root: str, task_ids: Iterable[str]) -> None:
        raise sqlite3.OperationalError('disk I/O error')

    def drop_first_eligible(self, project_root: str, task_ids: Iterable[str]) -> None:
        raise sqlite3.OperationalError('disk I/O error')


class TestAnchors:
    def test_first_candidacy_stamps_once_and_never_moves(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A', 'B'}, now=_at(0))
        clock.observe({'A', 'B', 'C'}, now=_at(1))

        assert clock.age_secs('A', _at(5)) == 5 * 3600
        assert clock.age_secs('C', _at(5)) == 4 * 3600
        assert clock.task_ids() == frozenset({'A', 'B', 'C'})

    def test_restart_reloads_anchors_instead_of_restamping(self, tmp_path: Path) -> None:
        EligibilityClock(_store(tmp_path), ROOT).observe({'A'}, now=_at(0))

        restarted = EligibilityClock(_store(tmp_path), ROOT)
        restarted.observe({'A'}, now=_at(72))

        assert restarted.age_secs('A', _at(72)) == 72 * 3600

    def test_forget_is_durable(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A', 'B'}, now=_at(0))
        clock.forget({'A'})

        restarted = EligibilityClock(_store(tmp_path), ROOT)
        assert restarted.task_ids() == frozenset({'B'})
        restarted.observe({'A'}, now=_at(10))
        assert restarted.age_secs('A', _at(12)) == 2 * 3600

    def test_anchors_are_scoped_to_their_project(self, tmp_path: Path) -> None:
        EligibilityClock(_store(tmp_path), ROOT).observe({'A'}, now=_at(0))

        assert EligibilityClock(_store(tmp_path), '/other').task_ids() == frozenset()

    def test_never_observed_task_has_zero_age(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        assert clock.age_secs('ghost', _at(3)) == 0.0

    def test_age_is_never_negative(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A'}, now=_at(5))
        assert clock.age_secs('A', _at(4)) == 0.0


class TestFirstEligible:
    def test_dispatch_and_repend_leave_the_first_eligible_stamp(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A'}, now=_at(0))
        assert clock.first_eligible_at('A') == _at(0)

        clock.forget({'A'})
        clock.observe({'A'}, now=_at(5))

        assert clock.first_eligible_at('A') == _at(0)
        assert clock.age_secs('A', _at(6)) == 3600

    def test_restart_reloads_the_stamp(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A', 'B'}, now=_at(0))
        clock.forget({'A'})

        restarted = EligibilityClock(_store(tmp_path), ROOT)

        assert restarted.first_eligible_at('A') == _at(0)
        assert restarted.first_eligible_at('B') == _at(0)
        assert restarted.task_ids() == frozenset({'B'})

    def test_drop_is_durable_and_leaves_the_watchdog_anchor(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A'}, now=_at(0))
        clock.drop_first_eligible({'A'})

        assert clock.first_eligible_at('A') is None
        assert clock.age_secs('A', _at(1)) == 3600

        restarted = EligibilityClock(_store(tmp_path), ROOT)
        assert restarted.first_eligible_at('A') is None
        assert restarted.age_secs('A', _at(1)) == 3600

        restarted.observe({'A'}, now=_at(7))
        assert restarted.first_eligible_at('A') == _at(0)
        assert restarted.age_secs('A', _at(8)) == 8 * 3600
        assert EligibilityClock(_store(tmp_path), ROOT).first_eligible_at('A') == _at(0)

    def test_a_task_with_neither_stamp_is_stamped_at_the_observing_tick(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A'}, now=_at(0))
        clock.forget({'A'})
        clock.drop_first_eligible({'A'})

        clock.observe({'A'}, now=_at(7))

        assert clock.first_eligible_at('A') == _at(7)
        assert clock.age_secs('A', _at(8)) == 3600
        assert EligibilityClock(_store(tmp_path), ROOT).first_eligible_at('A') == _at(7)

    def test_a_missing_stamp_is_taken_from_the_held_watchdog_anchor(
        self, tmp_path: Path,
    ) -> None:
        store = _store(tmp_path)
        clock = EligibilityClock(store, ROOT)
        clock.observe({'A'}, now=_at(-3))
        clock.drop_first_eligible({'A'})

        clock.observe({'A'}, now=_at(0))

        assert clock.first_eligible_at('A') == _at(-3)
        assert store.first_eligible_rows(ROOT)['A'] == FirstEligibleRow(_at(-3), None)
        assert EligibilityClock(_store(tmp_path), ROOT).first_eligible_at('A') == _at(-3)
        assert clock.age_secs('A', _at(0)) == 3 * 3600

    def test_stamps_are_scoped_to_their_project(self, tmp_path: Path) -> None:
        EligibilityClock(_store(tmp_path), ROOT).observe({'A'}, now=_at(0))

        other = EligibilityClock(_store(tmp_path), '/other')
        assert other.first_eligible_at('A') is None
        assert other.first_eligible_ids() == frozenset()

    def test_store_rows_mark_observed_stamps_as_not_seeded(
        self, tmp_path: Path,
    ) -> None:
        store = _store(tmp_path)
        EligibilityClock(store, ROOT).observe({'A', 'B'}, now=_at(2))

        assert store.first_eligible_rows(ROOT) == {
            'A': FirstEligibleRow(at=_at(2), seeded_from=None),
            'B': FirstEligibleRow(at=_at(2), seeded_from=None),
        }

    def test_first_eligible_ids_lists_the_stamped_tasks(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A', 'B'}, now=_at(0))
        clock.forget({'A', 'B'})
        clock.drop_first_eligible({'B'})

        assert clock.first_eligible_ids() == frozenset({'A'})

    def test_memory_only_clock_tracks_stamps(self) -> None:
        clock = EligibilityClock(None, ROOT)
        clock.observe({'A'}, now=_at(0))
        clock.forget({'A'})
        clock.observe({'A'}, now=_at(3))
        assert clock.first_eligible_at('A') == _at(0)

        clock.drop_first_eligible({'A'})
        assert clock.first_eligible_ids() == frozenset()

    def test_store_write_errors_leave_memory_authoritative(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        clock = EligibilityClock(
            _BrokenWritesStore(tmp_path / 'scheduler_eligibility.db'), ROOT,
        )
        with caplog.at_level(logging.WARNING, logger='orchestrator.eligibility_clock'):
            clock.observe({'A', 'B'}, now=_at(0))
            clock.forget({'A'})
            clock.drop_first_eligible({'B'})

        assert clock.first_eligible_at('A') == _at(0)
        assert clock.first_eligible_ids() == frozenset({'A'})
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 3

    def test_a_db_from_the_one_table_schema_gains_the_new_table(
        self, tmp_path: Path,
    ) -> None:
        db = tmp_path / 'scheduler_eligibility.db'
        conn = sqlite3.connect(str(db))
        with conn:
            conn.execute(
                'CREATE TABLE eligibility_anchors ('
                'project_root TEXT NOT NULL, task_id TEXT NOT NULL, '
                'eligible_since TEXT NOT NULL, PRIMARY KEY (project_root, task_id))'
            )
            conn.execute(
                'INSERT INTO eligibility_anchors VALUES (?, ?, ?)',
                (ROOT, 'OLD', _at(-1).isoformat()),
            )
        conn.close()

        clock = EligibilityClock(EligibilityClockStore(db), ROOT)
        clock.observe({'OLD', 'NEW'}, now=_at(0))

        assert clock.age_secs('OLD', _at(0)) == 3600
        assert clock.first_eligible_at('OLD') == _at(-1)
        assert clock.first_eligible_at('NEW') == _at(0)
        assert EligibilityClock(EligibilityClockStore(db), ROOT).first_eligible_ids() == (
            frozenset({'OLD', 'NEW'})
        )


class _BrokenSeedStore(EligibilityClockStore):
    def seed_first_eligible(
        self, project_root: str, stamps: Mapping[str, SeededStamp], *,
        seeded_at: datetime,
    ) -> None:
        raise sqlite3.OperationalError('disk I/O error')


def _three_sources() -> dict[str, SeededStamp]:
    return {
        'A': SeededStamp(_at(-10), SeedSource.ELIGIBILITY_ANCHOR),
        'B': SeededStamp(_at(-20), SeedSource.DISPATCH_EVENT),
        'C': SeededStamp(_at(-30), SeedSource.UPDATED_AT),
    }


class TestSeed:
    def test_seed_stamps_counts_every_source_and_flips_the_marker(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        assert clock.first_eligible_seeded is False

        counts = clock.seed(_three_sources(), now=_at(0))

        assert counts == {
            SeedSource.ELIGIBILITY_ANCHOR: 1,
            SeedSource.DISPATCH_EVENT: 1,
            SeedSource.UPDATED_AT: 1,
        }
        assert clock.first_eligible_at('A') == _at(-10)
        assert clock.first_eligible_at('B') == _at(-20)
        assert clock.first_eligible_at('C') == _at(-30)
        assert clock.first_eligible_seeded is True

    def test_counts_carry_every_source_even_at_zero(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)

        counts = clock.seed(
            {'A': SeededStamp(_at(-1), SeedSource.UPDATED_AT)}, now=_at(0),
        )

        assert counts == {
            SeedSource.ELIGIBILITY_ANCHOR: 0,
            SeedSource.DISPATCH_EVENT: 0,
            SeedSource.UPDATED_AT: 1,
        }

    def test_seeded_rows_are_marked_with_their_source(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        clock = EligibilityClock(store, ROOT)
        clock.observe({'O'}, now=_at(-1))
        clock.seed(_three_sources(), now=_at(0))

        assert store.first_eligible_rows(ROOT) == {
            'A': FirstEligibleRow(_at(-10), SeedSource.ELIGIBILITY_ANCHOR),
            'B': FirstEligibleRow(_at(-20), SeedSource.DISPATCH_EVENT),
            'C': FirstEligibleRow(_at(-30), SeedSource.UPDATED_AT),
            'O': FirstEligibleRow(_at(-1), None),
        }

    def test_an_observed_stamp_later_than_the_evidence_moves_earlier(
        self, tmp_path: Path,
    ) -> None:
        store = _store(tmp_path)
        clock = EligibilityClock(store, ROOT)
        clock.observe({'A'}, now=_at(-1))

        counts = clock.seed(_three_sources(), now=_at(0))

        assert counts[SeedSource.ELIGIBILITY_ANCHOR] == 1
        assert clock.first_eligible_at('A') == _at(-10)
        assert store.first_eligible_rows(ROOT)['A'] == FirstEligibleRow(
            _at(-10), SeedSource.ELIGIBILITY_ANCHOR,
        )
        assert EligibilityClock(_store(tmp_path), ROOT).first_eligible_at('A') == _at(-10)

    @pytest.mark.parametrize('observed_hours', [-20, -10])
    def test_an_observed_stamp_no_later_than_the_evidence_is_kept_uncounted_and_unmarked(
        self, tmp_path: Path, observed_hours: float,
    ) -> None:
        store = _store(tmp_path)
        clock = EligibilityClock(store, ROOT)
        clock.observe({'A'}, now=_at(observed_hours))

        counts = clock.seed(_three_sources(), now=_at(0))

        assert counts[SeedSource.ELIGIBILITY_ANCHOR] == 0
        assert clock.first_eligible_at('A') == _at(observed_hours)
        assert store.first_eligible_rows(ROOT)['A'] == FirstEligibleRow(
            _at(observed_hours), None,
        )

    def test_the_store_never_moves_a_stamp_later(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        EligibilityClock(store, ROOT).observe({'A'}, now=_at(-20))

        store.seed_first_eligible(ROOT, {
            'A': SeededStamp(_at(-10), SeedSource.DISPATCH_EVENT),
            'N': SeededStamp(_at(-5), SeedSource.UPDATED_AT),
        }, seeded_at=_at(0))

        assert store.first_eligible_rows(ROOT) == {
            'A': FirstEligibleRow(_at(-20), None),
            'N': FirstEligibleRow(_at(-5), SeedSource.UPDATED_AT),
        }

    def test_the_store_compares_stamps_chronologically(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        EligibilityClock(store, ROOT).observe(
            {'A'}, now=_at(-1) + timedelta(seconds=0.5),
        )

        store.seed_first_eligible(
            ROOT, {'A': SeededStamp(_at(-1), SeedSource.DISPATCH_EVENT)},
            seeded_at=_at(0),
        )

        assert store.first_eligible_rows(ROOT)['A'] == FirstEligibleRow(
            _at(-1), SeedSource.DISPATCH_EVENT,
        )

    def test_a_restarted_clock_reads_the_marker_and_the_seeded_stamps(
        self, tmp_path: Path,
    ) -> None:
        EligibilityClock(_store(tmp_path), ROOT).seed(_three_sources(), now=_at(0))

        restarted = EligibilityClock(_store(tmp_path), ROOT)

        assert restarted.first_eligible_seeded is True
        assert restarted.first_eligible_at('B') == _at(-20)
        assert _store(tmp_path).seeded_at(ROOT) == _at(0)

    def test_a_second_seed_on_the_same_clock_is_refused(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        clock = EligibilityClock(store, ROOT)
        clock.seed(_three_sources(), now=_at(0))

        with pytest.raises(FirstEligibleAlreadySeeded) as raised:
            clock.seed({'D': SeededStamp(_at(-5), SeedSource.UPDATED_AT)}, now=_at(1))

        assert ROOT in str(raised.value)
        assert _at(0).isoformat() in str(raised.value)
        assert clock.first_eligible_at('D') is None
        assert 'D' not in store.first_eligible_rows(ROOT)

    def test_a_second_seed_after_a_restart_is_refused(self, tmp_path: Path) -> None:
        EligibilityClock(_store(tmp_path), ROOT).seed(_three_sources(), now=_at(0))
        restarted = EligibilityClock(_store(tmp_path), ROOT)

        with pytest.raises(FirstEligibleAlreadySeeded) as raised:
            restarted.seed(
                {'D': SeededStamp(_at(-5), SeedSource.UPDATED_AT)}, now=_at(1),
            )

        assert ROOT in str(raised.value)
        assert _at(0).isoformat() in str(raised.value)
        assert 'D' not in _store(tmp_path).first_eligible_rows(ROOT)

    def test_the_marker_refuses_a_second_writer_the_clock_could_not_see(
        self, tmp_path: Path,
    ) -> None:
        first = EligibilityClock(_store(tmp_path), ROOT)
        second = EligibilityClock(_store(tmp_path), ROOT)
        first.seed(_three_sources(), now=_at(0))

        with pytest.raises(FirstEligibleAlreadySeeded) as raised:
            second.seed(
                {'D': SeededStamp(_at(-5), SeedSource.UPDATED_AT)}, now=_at(1),
            )

        assert ROOT in str(raised.value)
        assert _at(0).isoformat() in str(raised.value)
        assert second.first_eligible_at('D') is None
        assert 'D' not in _store(tmp_path).first_eligible_rows(ROOT)
        assert _store(tmp_path).seeded_at(ROOT) == _at(0)

    def test_a_store_fault_propagates_and_leaves_everything_unseeded(
        self, tmp_path: Path,
    ) -> None:
        db = tmp_path / 'scheduler_eligibility.db'
        clock = EligibilityClock(_BrokenSeedStore(db), ROOT)

        with pytest.raises(sqlite3.OperationalError):
            clock.seed(_three_sources(), now=_at(0))

        assert clock.first_eligible_seeded is False
        assert clock.first_eligible_ids() == frozenset()
        assert EligibilityClockStore(db).seeded_at(ROOT) is None
        assert EligibilityClockStore(db).first_eligible_rows(ROOT) == {}

    def test_the_memory_only_clock_seeds_in_memory(self) -> None:
        clock = EligibilityClock(None, ROOT)

        clock.seed(_three_sources(), now=_at(0))

        assert clock.first_eligible_seeded is True
        assert clock.first_eligible_at('C') == _at(-30)
        with pytest.raises(FirstEligibleAlreadySeeded):
            clock.seed(_three_sources(), now=_at(1))

    def test_a_naive_stamp_is_refused_by_name(self, tmp_path: Path) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)

        with pytest.raises(ValueError, match='NAIVE'):
            clock.seed(
                {'NAIVE': SeededStamp(datetime(2026, 1, 1), SeedSource.UPDATED_AT)},
                now=_at(0),
            )

        assert clock.first_eligible_seeded is False

    def test_an_unknown_stored_source_loads_as_unseeded_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = _store(tmp_path)
        conn = sqlite3.connect(str(store.db_path))
        with conn:
            conn.execute(
                'INSERT INTO first_eligible VALUES (?, ?, ?, ?)',
                (ROOT, 'X', _at(0).isoformat(), 'bogus'),
            )
        conn.close()

        with caplog.at_level(logging.WARNING, logger='orchestrator.eligibility_clock'):
            rows = store.first_eligible_rows(ROOT)

        assert rows == {'X': FirstEligibleRow(_at(0), None)}
        assert sum(r.levelno == logging.WARNING for r in caplog.records) == 1

    def test_anchors_is_a_read_only_view_of_the_watchdog_anchors(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'A'}, now=_at(0))
        clock.forget({'A'})
        clock.observe({'B'}, now=_at(1))

        anchors = clock.anchors()

        assert dict(anchors) == {'B': _at(1)}
        assert not isinstance(anchors, MutableMapping)

    def test_anchors_is_a_snapshot_later_observes_and_forgets_leave_alone(
        self, tmp_path: Path,
    ) -> None:
        clock = EligibilityClock(_store(tmp_path), ROOT)
        clock.observe({'B'}, now=_at(1))
        anchors = clock.anchors()

        clock.observe({'C'}, now=_at(2))
        clock.forget({'B'})

        assert dict(anchors) == {'B': _at(1)}


class TestFailOpen:
    def test_store_write_errors_leave_memory_authoritative(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        clock = EligibilityClock(
            _BrokenWritesStore(tmp_path / 'scheduler_eligibility.db'), ROOT,
        )
        with caplog.at_level(logging.WARNING, logger='orchestrator.eligibility_clock'):
            clock.observe({'A'}, now=_at(0))
            clock.observe({'A', 'B'}, now=_at(1))
            clock.forget({'B'})

        assert clock.age_secs('A', _at(2)) == 2 * 3600
        assert clock.task_ids() == frozenset({'A'})
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_unreadable_store_starts_empty(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = _store(tmp_path)
        store.db_path.unlink()
        store.db_path.mkdir()

        with caplog.at_level(logging.WARNING, logger='orchestrator.eligibility_clock'):
            clock = EligibilityClock(store, ROOT)

        assert clock.task_ids() == frozenset()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_memory_only_clock(self) -> None:
        clock = EligibilityClock(None, ROOT)
        clock.observe({'A'}, now=_at(0))
        assert clock.age_secs('A', _at(1)) == 3600
        clock.forget({'A'})
        assert clock.task_ids() == frozenset()


class TestStoreFromConfig:
    def test_from_config_uses_the_canonical_path(self, tmp_path: Path) -> None:
        from orchestrator.config import OrchestratorConfig

        config = OrchestratorConfig(project_root=tmp_path)
        store = EligibilityClockStore.from_config(config)

        assert store.db_path == config.eligibility_clock_db_path
        assert store.db_path.exists()
