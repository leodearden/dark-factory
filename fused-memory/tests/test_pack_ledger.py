"""The pack ledger: plans/followup-packing-sweep-prd.md §4.3.

Every test drives :class:`PackLedger` through its public methods over a db under ``tmp_path``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from fused_memory.middleware.curation_deferral import DeferReason
from fused_memory.middleware.followup_packing import PackExclusion
from fused_memory.middleware.pack_ledger import (
    LEDGER_FILENAME,
    PackLedger,
    RunTally,
    SweepStop,
    default_ledger_path,
)

PROJECT = 'proj-a'
OTHER_PROJECT = 'proj-b'
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> PackLedger:
    return PackLedger(tmp_path / 'ledger' / LEDGER_FILENAME)


def _tally(**overrides: object) -> RunTally:
    fields: dict[str, object] = {
        'held': 140,
        'candidates': 6,
        'reimaged': 1,
        'judged': 4,
        'proposed': 3,
        'rejected': 1,
        'applied': 0,
        'refused': 0,
        'exclusions': {PackExclusion.CLAIMED: 2, PackExclusion.RIDER_RESERVED: 9},
        'stopped_reason': None,
        'finished_at': T0 + timedelta(minutes=5),
    }
    fields.update(overrides)
    return RunTally.model_validate(fields)


class TestProducerProof:
    def test_a_fresh_ledger_has_written_nothing(self, ledger: PackLedger) -> None:
        assert ledger.producer_has_written() == {'runs': False, 'proposals': False, 'outcomes': False}

    def test_a_started_run_proves_the_runs_table_alone(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)

        assert ledger.producer_has_written() == {'runs': True, 'proposals': False, 'outcomes': False}


class TestRuns:
    def test_reopening_the_same_path_keeps_earlier_rows(self, tmp_path: Path) -> None:
        path = tmp_path / LEDGER_FILENAME
        run_id = PackLedger(path).start_run(PROJECT, 'observe', started_at=T0)

        reopened = PackLedger(path)

        assert [record.run_id for record in reopened.runs(PROJECT)] == [run_id]

    def test_run_ids_increase(self, ledger: PackLedger) -> None:
        first = ledger.start_run(PROJECT, 'observe', started_at=T0)
        second = ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0)
        third = ledger.start_run(PROJECT, 'enforce', started_at=T0 + timedelta(days=1))

        assert first < second < third

    def test_a_finished_run_reads_back_its_tally_and_mode(self, ledger: PackLedger) -> None:
        run_id = ledger.start_run(PROJECT, 'enforce', started_at=T0)
        tally = _tally()

        ledger.finish_run(run_id, tally)

        [record] = ledger.runs(PROJECT)
        assert (record.run_id, record.project_id, record.mode, record.started_at) == (
            run_id, PROJECT, 'enforce', T0,
        )
        assert record.tally == tally

    @pytest.mark.parametrize(
        'stopped_reason',
        [DeferReason.ALL_ACCOUNTS_CAPPED, SweepStop.JUDGE_CALL_CAP, None],
    )
    def test_the_stop_reason_round_trips_in_its_own_vocabulary(
        self, ledger: PackLedger, stopped_reason: DeferReason | SweepStop | None,
    ) -> None:
        run_id = ledger.start_run(PROJECT, 'observe', started_at=T0)

        ledger.finish_run(run_id, _tally(stopped_reason=stopped_reason))

        [record] = ledger.runs(PROJECT)
        assert record.tally is not None
        assert record.tally.stopped_reason == stopped_reason
        assert type(record.tally.stopped_reason) is type(stopped_reason)

    def test_a_run_that_never_finished_reads_back_without_a_tally(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)

        [record] = ledger.runs(PROJECT)

        assert record.tally is None

    def test_runs_reads_only_the_named_project(self, ledger: PackLedger) -> None:
        mine = ledger.start_run(PROJECT, 'observe', started_at=T0)
        ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0)

        assert [record.run_id for record in ledger.runs(PROJECT)] == [mine]

    def test_finishing_an_unknown_run_is_refused_naming_it(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='4242'):
            ledger.finish_run(4242, _tally())

    def test_a_naive_start_time_is_refused(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='timezone-aware'):
            ledger.start_run(PROJECT, 'observe', started_at=T0.replace(tzinfo=None))


class TestLastRunStartedAt:
    def test_an_empty_ledger_has_no_last_run(self, ledger: PackLedger) -> None:
        assert ledger.last_run_started_at() is None

    def test_the_latest_start_across_projects(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)
        ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0 + timedelta(hours=3, microseconds=5))
        ledger.start_run(PROJECT, 'observe', started_at=T0 + timedelta(hours=1))

        assert ledger.last_run_started_at() == T0 + timedelta(hours=3, microseconds=5)

    def test_a_start_in_another_offset_compares_by_instant(self, ledger: PackLedger) -> None:
        later_in_pacific = (T0 + timedelta(hours=2)).astimezone(timezone(timedelta(hours=-8)))
        ledger.start_run(PROJECT, 'observe', started_at=T0 + timedelta(hours=1))
        ledger.start_run(PROJECT, 'observe', started_at=later_in_pacific)

        assert ledger.last_run_started_at() == T0 + timedelta(hours=2)


class TestDefaultLedgerPath:
    def test_it_lives_in_the_data_dir_the_environment_names(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        monkeypatch.setenv('DARK_FACTORY_DATA_DIR', str(tmp_path / 'elsewhere'))

        assert default_ledger_path() == tmp_path / 'elsewhere' / 'pack_sweep.db'

    def test_without_the_environment_it_is_under_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('DARK_FACTORY_DATA_DIR', raising=False)

        assert default_ledger_path() == Path('data') / 'pack_sweep.db'
