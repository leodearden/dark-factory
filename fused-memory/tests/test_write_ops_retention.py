"""Tests for the write_ops retention policy: its horizons and the pass that runs them."""

import asyncio
import contextlib
import logging
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from fused_memory.config.schema import WriteJournalConfig
from fused_memory.services import write_journal, write_ops_retention
from fused_memory.services.write_journal import WRITE_OPS_PRUNE_BATCH_SQL, WriteJournal
from fused_memory.services.write_ops_retention import (
    prune_write_ops_pass,
    run_periodic_write_ops_prune,
)

pytestmark = pytest.mark.medium

_KIND_TIME_SEEK_AND_WHY = (
    'SEARCH write_ops USING INDEX idx_wo_kind_time (kind=? AND created_at>? AND created_at<?)',
    'unless the (kind, created_at) seek is bounded on both sides, a batch re-walks every '
    'row an earlier batch passed over, which measured 9.4 s cold in one statement on the '
    'live journal',
)
_SEEK_AND_WHY_BY_HORIZON = {
    'read': (
        'SEARCH write_ops USING INDEX idx_wo_read_horizon_time (created_at>? AND created_at<?)',
        'a kind_time seek visits every kept search row in range, which measured 40 s cold '
        'on the live journal on 2026-11-17',
    ),
    'search': _KIND_TIME_SEEK_AND_WHY,
    'write': _KIND_TIME_SEEK_AND_WHY,
}


@pytest_asyncio.fixture
async def journal(tmp_path):
    j = WriteJournal(tmp_path / 'test_wj')
    await j.initialize()
    yield j
    await j.close()


@pytest.mark.parametrize('horizon', list(WRITE_OPS_PRUNE_BATCH_SQL))
@pytest.mark.asyncio
async def test_every_prune_batch_seeks_between_its_resume_point_and_cutoff(journal, horizon):
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        plan = conn.execute(
            f'EXPLAIN QUERY PLAN {WRITE_OPS_PRUNE_BATCH_SQL[horizon]}',
            ('2026-01-01T00:00:00+00:00', '2026-02-01T00:00:00+00:00', 1),
        ).fetchall()
    details = [row[3] for row in plan]
    expected_seek, why = _SEEK_AND_WHY_BY_HORIZON[horizon]
    assert expected_seek in details, f'the {horizon} batch plans as {details}: {why}'
    assert not any('TEMP B-TREE' in detail for detail in details), (
        f'the {horizon} batch sorts instead of reading created_at order off the index'
    )


async def _seed(
    journal: WriteJournal, *, operation: str, kind: str, age_days: float, success: bool = True
) -> str:
    """One stored row, aged. Since task 5405 a successful non-search read is
    counted, not stored, so a read-horizon row is seeded as a failed read."""
    op_id = str(uuid.uuid4())
    await journal.log_write_op(write_op_id=op_id, operation=operation, kind=kind, success=success)
    created_at = (datetime.now(UTC) - timedelta(days=age_days)).isoformat()
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        conn.execute('UPDATE write_ops SET created_at = ? WHERE id = ?', (created_at, op_id))
        conn.commit()
    return op_id


def _surviving_ids(journal: WriteJournal) -> set[str]:
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        return {row[0] for row in conn.execute('SELECT id FROM write_ops')}


def _null_operation(journal: WriteJournal, op_id: str) -> None:
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        conn.execute('UPDATE write_ops SET operation = NULL WHERE id = ?', (op_id,))
        conn.commit()


@pytest.mark.asyncio
async def test_a_read_with_no_operation_is_pruned_on_the_read_horizon(journal):
    config = WriteJournalConfig(
        read_retention_days=10, search_retention_days=1000, write_retention_days=1000
    )
    nameless_read = await _seed(
        journal, operation='get_task', kind='read', success=False, age_days=20
    )
    _null_operation(journal, nameless_read)
    search = await _seed(journal, operation='search', kind='read', age_days=20)
    nameless_write = await _seed(journal, operation='add_memory', kind='write', age_days=20)
    _null_operation(journal, nameless_write)

    deleted = await prune_write_ops_pass(journal, config)

    remaining = _surviving_ids(journal)
    assert deleted == 1 and nameless_read not in remaining, (
        'a read with a NULL operation matched neither the read nor the search '
        'horizon, so it was kept forever'
    )
    assert {search, nameless_write} <= remaining


@pytest.mark.asyncio
async def test_pass_takes_every_horizon_from_the_config(journal):
    config = WriteJournalConfig(
        read_retention_days=10, search_retention_days=15, write_retention_days=15
    )
    rows = [('get_task', 'read', False), ('search', 'read', True), ('add_memory', 'write', True)]
    aged = {
        await _seed(journal, operation=op, kind=kind, success=ok, age_days=20)
        for op, kind, ok in rows
    }
    recent = {
        await _seed(journal, operation=op, kind=kind, success=ok, age_days=5)
        for op, kind, ok in rows
    }

    deleted = await prune_write_ops_pass(journal, config)

    assert deleted == 3, (
        f'expected the three 20-day rows deleted, got {deleted}; the shipped '
        'defaults (30/365/730) would delete none, so this pins the config mapping'
    )
    remaining = _surviving_ids(journal)
    assert aged.isdisjoint(remaining)
    assert recent <= remaining


@pytest.mark.asyncio
async def test_pass_takes_its_row_budget_from_the_config(journal):
    config = WriteJournalConfig(
        read_retention_days=10, prune_max_rows_per_run=1, prune_batch_size=1
    )
    for _ in range(2):
        await _seed(journal, operation='get_task', kind='read', success=False, age_days=20)

    assert await prune_write_ops_pass(journal, config) == 1
    assert len(_surviving_ids(journal)) == 1


@pytest.mark.asyncio
async def test_the_next_pass_resumes_a_backlog_the_row_budget_left(journal):
    config = WriteJournalConfig(
        read_retention_days=10, prune_max_rows_per_run=2, prune_batch_size=1
    )
    for _ in range(4):
        await _seed(journal, operation='get_task', kind='read', success=False, age_days=20)

    assert await prune_write_ops_pass(journal, config) == 2
    assert await prune_write_ops_pass(journal, config) == 2
    assert not _surviving_ids(journal), 'a pass resumed past rows its budget left behind'


@pytest.mark.asyncio
async def test_each_horizon_resumes_where_the_last_pass_drained_it(journal):
    config = WriteJournalConfig(read_retention_days=10)
    await _seed(journal, operation='get_task', kind='read', success=False, age_days=20)
    assert await prune_write_ops_pass(journal, config) == 1

    behind = await _seed(journal, operation='get_task', kind='read', success=False, age_days=30)

    assert await prune_write_ops_pass(journal, config) == 0, (
        'the second pass re-walked the range the first one drained'
    )
    assert behind in _surviving_ids(journal)

    restarted = WriteJournal(journal.data_dir)
    await restarted.initialize()
    try:
        assert await prune_write_ops_pass(restarted, config) == 1, (
            'a restarted journal must walk each horizon once from its oldest row'
        )
    finally:
        await restarted.close()


@pytest.mark.parametrize(
    ('dropped_index', 'seeded', 'config'),
    [
        (
            write_journal.READ_HORIZON_INDEX,
            {'operation': 'get_task', 'kind': 'read', 'success': False},
            WriteJournalConfig(read_retention_days=10),
        ),
        (
            write_journal.KIND_TIME_INDEX,
            {'operation': 'search', 'kind': 'read'},
            WriteJournalConfig(read_retention_days=10, search_retention_days=15),
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_pass_without_its_horizon_index_fails_loudly_instead_of_scanning(
    journal, caplog, dropped_index, seeded, config
):
    aged = await _seed(journal, age_days=20, **seeded)
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        conn.execute(f'DROP INDEX {dropped_index}')

    with caplog.at_level(logging.ERROR, logger=write_journal.__name__):
        deleted = await prune_write_ops_pass(journal, config)

    assert deleted == 0 and aged in _surviving_ids(journal), (
        f'the prune deleted without {dropped_index}, so it scanned the table'
    )
    assert any(
        record.levelno == logging.ERROR and dropped_index in record.getMessage()
        for record in caplog.records
    ), 'the missing index must be named at ERROR'


@pytest.mark.asyncio
async def test_a_restart_rebuilds_a_missing_read_horizon_index(journal):
    aged = await _seed(journal, operation='get_task', kind='read', success=False, age_days=20)
    await journal.close()
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        conn.execute('DROP INDEX idx_wo_read_horizon_time')

    restarted = WriteJournal(journal.data_dir)
    await restarted.initialize()
    try:
        assert await prune_write_ops_pass(restarted, WriteJournalConfig(read_retention_days=10)) == 1
        assert aged not in _surviving_ids(restarted)
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_a_restart_rebuilds_a_read_horizon_index_whose_predicate_is_stale(journal):
    aged = await _seed(journal, operation='get_task', kind='read', success=False, age_days=20)
    _null_operation(journal, aged)
    await journal.close()
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        conn.execute('DROP INDEX idx_wo_read_horizon_time')
        conn.execute(
            'CREATE INDEX idx_wo_read_horizon_time ON write_ops(created_at) '
            "WHERE kind = 'read' AND operation <> 'search'"
        )

    restarted = WriteJournal(journal.data_dir)
    await restarted.initialize()
    try:
        assert await prune_write_ops_pass(restarted, WriteJournalConfig(read_retention_days=10)) == 1, (
            'the restart kept an index whose WHERE no longer matches the read '
            "horizon's, so INDEXED BY had no query solution and every horizon halted"
        )
        assert aged not in _surviving_ids(restarted)
        with contextlib.closing(sqlite3.connect(restarted.db_path)) as conn:
            (index_sql,) = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'idx_wo_read_horizon_time'"
            ).fetchone()
        assert index_sql == write_journal.READ_HORIZON_INDEX_SQL
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_a_search_is_journalled_as_a_read_whatever_kind_it_is_given(journal, caplog):
    config = WriteJournalConfig(read_retention_days=10, search_retention_days=15)

    with caplog.at_level(logging.WARNING, logger=write_journal.__name__):
        mislabelled = await _seed(journal, operation='search', kind='write', age_days=20)

    assert await prune_write_ops_pass(journal, config) == 1, (
        'a search journalled as kind=write escaped the 15-day search horizon and '
        'would be kept until the 730-day write horizon'
    )
    assert mislabelled not in _surviving_ids(journal)
    assert any(
        mislabelled in record.getMessage() and "kind='write'" in record.getMessage()
        for record in caplog.records
    ), 'the override must name the write_op and the kind it was given'


class _RecordingJournal(WriteJournal):
    """Records each prune pass's bounds instead of touching a database."""

    def __init__(self, data_dir, *, fail_first: bool = False):
        super().__init__(data_dir)
        self.passes: list[dict] = []
        self.pass_ran = asyncio.Event()
        self._fail_next = fail_first

    async def prune_write_ops(
        self,
        *,
        read_older_than_days: float,
        search_older_than_days: float,
        write_older_than_days: float,
        batch_size: int,
        max_rows: int,
        max_seconds: float,
    ) -> int:
        self.passes.append({
            'read_older_than_days': read_older_than_days,
            'search_older_than_days': search_older_than_days,
            'write_older_than_days': write_older_than_days,
            'batch_size': batch_size,
            'max_rows': max_rows,
            'max_seconds': max_seconds,
        })
        self.pass_ran.set()
        if self._fail_next:
            self._fail_next = False
            raise RuntimeError('prune pass failed')
        return 0

    async def wait_for_passes(self, count: int) -> None:
        while len(self.passes) < count:
            self.pass_ran.clear()
            await self.pass_ran.wait()


async def _cancel(task: asyncio.Task) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_loop_sleeps_before_its_first_pass(tmp_path):
    fake = _RecordingJournal(tmp_path)
    task = asyncio.create_task(
        run_periodic_write_ops_prune(fake, WriteJournalConfig(prune_interval_seconds=60))
    )

    await asyncio.sleep(0.05)

    assert fake.passes == [], 'the startup pass already ran; the loop must sleep first'
    await _cancel(task)


@pytest.mark.asyncio
async def test_loop_runs_a_pass_per_interval_until_cancelled(tmp_path):
    fake = _RecordingJournal(tmp_path)
    config = WriteJournalConfig(prune_interval_seconds=0.01)
    task = asyncio.create_task(run_periodic_write_ops_prune(fake, config))

    await asyncio.wait_for(fake.wait_for_passes(2), timeout=2.0)
    await _cancel(task)

    assert task.cancelled(), 'the loop must end cancelled, not swallow the cancel'
    expected = {
        'read_older_than_days': config.read_retention_days,
        'search_older_than_days': config.search_retention_days,
        'write_older_than_days': config.write_retention_days,
        'batch_size': config.prune_batch_size,
        'max_rows': config.prune_max_rows_per_run,
        'max_seconds': config.prune_max_seconds,
    }
    assert all(bounds == expected for bounds in fake.passes)


@pytest.mark.asyncio
async def test_a_failing_pass_does_not_stop_the_loop(tmp_path, caplog):
    fake = _RecordingJournal(tmp_path, fail_first=True)
    config = WriteJournalConfig(prune_interval_seconds=0.01)

    with caplog.at_level(logging.ERROR, logger=write_ops_retention.__name__):
        task = asyncio.create_task(run_periodic_write_ops_prune(fake, config))
        await asyncio.wait_for(fake.wait_for_passes(2), timeout=2.0)
        await _cancel(task)

    assert any(
        record.name == write_ops_retention.__name__ and record.levelno == logging.ERROR
        for record in caplog.records
    ), 'a failed pass must be logged at ERROR by the retention loop'
