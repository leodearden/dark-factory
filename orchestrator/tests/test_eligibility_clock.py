"""The durable eligibility clock: one wall-clock anchor per dispatch candidate."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from orchestrator.eligibility_clock import (
    EligibilityClock,
    EligibilityClockStore,
    FirstEligibleRow,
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
        assert restarted.first_eligible_at('A') == _at(7)
        assert restarted.age_secs('A', _at(8)) == 8 * 3600
        assert EligibilityClock(_store(tmp_path), ROOT).first_eligible_at('A') == _at(7)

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
        assert clock.first_eligible_at('OLD') == _at(0)
        assert clock.first_eligible_at('NEW') == _at(0)
        assert EligibilityClock(EligibilityClockStore(db), ROOT).first_eligible_ids() == (
            frozenset({'OLD', 'NEW'})
        )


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
