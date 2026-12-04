"""B10 of ``plans/merge-status-durable-non-landed-prd.md``'s Boundary-test sketch: cross-run lookup cost.

The sibling of ``escalation/tests/test_merge_status_boundary.py`` (rows B1-B9).
On a store of at least 300k events and 2,500 merge_finalized rows, B10 replays
the cross-run reads the real merge_status issues for each poll, recorded off
the store.  It asserts two bounds.  Each read's query plan SEARCHes one of task
6927's partial ``idx_mf_*`` indexes.  The median of 200 wall-clock replays is
under 50 ms: INV-8 (``docs/legibility/design-invariants.md``) bounds event-loop
wall time, and merge_status's cross-run reads run synchronously inside its
async resolver.  The PRD's B10 row records why these bounds replaced a p99
bound.  Git is deliberately not touched: B10 is scoped to the cross-run read.
The seed writes the store once, without fsync, and hands it back in WAL mode
itself, so EventStore's reopen switches no journal mode; every replayed read
then runs on it with production pragmas, while a connection held open for the
module, as the running orchestrator holds runs.db, keeps each read's close from
unlinking the -wal and -shm files, so the median times the indexed read and not
file creation.
"""
from __future__ import annotations

import json
import os
import sqlite3
import statistics
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from escalation.queue import EscalationQueue
from escalation.server import create_server
from fastmcp.tools.function_tool import FunctionTool
from shared.merge_state import MergeState
from shared.sqlite_durability import require_wal_journal_mode

from orchestrator.event_store import EventStore, EventType

pytestmark = pytest.mark.xdist_group('merge_status_boundary_b10')

_BOUND_MS = 50.0
_SAMPLES = 200
_ABSENT = 'absent-from-every-run'


_EVENTS = 300_000
_RUNS = 228
_TASKS = 1000
_MERGE_FINALIZED_EVERY = 115
_MERGE_FINALIZED_ROWS = len(range(0, _EVENTS, _MERGE_FINALIZED_EVERY))
_TRAIN_MEMBER_EVERY = 40
_ABSORBING_EVERY = 64
_NOISE_DATA = json.dumps({'phase': 'verify', 'detail': 'x' * 170})
_INSERT = (
    'INSERT INTO events '
    '(timestamp, run_id, task_id, event_type, phase, role, data, cost_usd, duration_ms) '
    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)'
)
_WRITE_AMPLIFICATION_BOUND = 1.25
_WAL_HEADER_VERSIONS = (2, 2)


@dataclass(frozen=True)
class _SeededStore:
    """A restarted run's view of the seeded store, with the sizes B10's premise names, what seeding it wrote and the header the seed left behind."""

    store: EventStore
    events: int
    merge_finalized: int
    written_bytes: int
    store_bytes: int
    header_versions_after_seed: tuple[int, int]


def _bytes_this_process_wrote() -> int:
    """The ``write_bytes`` counter of ``/proc/self/io``: bytes this process has sent toward storage."""
    counters = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    return int(counters['write_bytes'])


def _header_versions(db: Path) -> tuple[int, int]:
    """The SQLite header's file-format write and read version bytes (offsets 18, 19): (1, 1) is a rollback-journal file, (2, 2) a WAL file."""
    with db.open('rb') as f:
        f.seek(18)
        write, read = f.read(2)
    return (write, read)


def _wal_file_inodes(db: Path) -> dict[str, int]:
    """The inode of each of *db*'s -wal and -shm files that exists, keyed by file name."""
    paths = (db.with_name(db.name + '-wal'), db.with_name(db.name + '-shm'))
    return {path.name: path.stat().st_ino for path in paths if path.exists()}


def _task_id(n: int) -> str:
    return str(1000 + n % _TASKS)


def _request_id(n: int) -> str:
    return f'mr-{n:08x}'


def _loser_id(n: int) -> str:
    return f'mr-loser-{n:08x}'


def _train_id(n: int) -> str:
    return f'coalesce-{_task_id(n)}-{n:08x}'


def _is_train_member(n: int) -> bool:
    return n % _TRAIN_MEMBER_EVERY == _TRAIN_MEMBER_EVERY - 1


def _is_absorbing(n: int) -> bool:
    return n % _ABSORBING_EVERY == _ABSORBING_EVERY - 1


def _merge_finalized_data(n: int) -> dict[str, object]:
    """The n-th row's payload, in orchestrator/src/orchestrator/merge_lane/worker.py::enqueue_merge_request's key set."""
    member = _is_train_member(n)
    state = 'superseded' if member else ('done', 'blocked', 'conflict')[n % 3]
    return {
        'request_id': _request_id(n),
        'branch': _task_id(n),
        'state': state,
        'snapshot_tip': f'{n:040x}',
        'merge_sha': f'{n + 1:040x}' if state == 'done' else None,
        'superseded_by': _train_id(n) if member else None,
        'generation': 1,
        'reason': 'post-merge verify failed' if state == 'blocked' else None,
        'landed_via_chain': None,
        'absorbed_request_ids': [_loser_id(n)] if _is_absorbing(n) else [],
    }


def _rows(start: datetime) -> Iterator[tuple[object, ...]]:
    for i in range(_EVENTS):
        timestamp = (start + timedelta(seconds=i)).isoformat()
        run_id = f'run-{i * _RUNS // _EVENTS:04d}'
        if i % _MERGE_FINALIZED_EVERY:
            yield (
                timestamp, run_id, _task_id(i), EventType.phase_exit.value,
                'verify', 'implementer', _NOISE_DATA, None, None,
            )
            continue
        n = i // _MERGE_FINALIZED_EVERY
        yield (
            timestamp, run_id, _task_id(n), EventType.merge_finalized.value,
            'merge', None, json.dumps(_merge_finalized_data(n)), None, None,
        )


def _drop_durability(conn: sqlite3.Connection) -> None:
    """Make the seed write the disposable store once, unsynced (test_b10_seeding_writes_the_store_once)."""
    (journal_mode,) = conn.execute('PRAGMA journal_mode=OFF').fetchone()
    assert journal_mode == 'off', (
        f'seed connection read back journal_mode={journal_mode!r}, not off; '
        'another connection may still hold the WAL'
    )
    conn.execute('PRAGMA synchronous=OFF')
    (synchronous,) = conn.execute('PRAGMA synchronous').fetchone()
    assert synchronous == 0, f'seed connection read back synchronous={synchronous}, not 0 (OFF)'


def _return_to_wal(conn: sqlite3.Connection) -> None:
    """Hand the seeded store back in WAL mode, unsynced, so EventStore's reopen has no mode switch to fsync (test_b10_seed_hands_over_a_wal_store)."""
    require_wal_journal_mode(conn.execute('PRAGMA journal_mode=WAL').fetchone())


@contextmanager
def _held_open(db: Path) -> Iterator[None]:
    """Hold *db* open as the running orchestrator holds runs.db, so no replayed read's close unlinks its -wal and -shm files (test_b10_a_replayed_read_neither_creates_nor_unlinks_the_wal_files)."""
    with closing(sqlite3.connect(db)) as conn:
        conn.execute('SELECT 1 FROM events LIMIT 1').fetchone()
        yield


@pytest.fixture(scope='module')
def production_sized_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_SeededStore]:
    db = tmp_path_factory.mktemp('merge_status_boundary_b10') / 'runs.db'
    before = _bytes_this_process_wrote()
    EventStore(db, 'run-seed')
    with closing(sqlite3.connect(db)) as conn:
        _drop_durability(conn)
        with conn:
            conn.executemany(_INSERT, _rows(datetime(2026, 1, 1, tzinfo=UTC)))
        _return_to_wal(conn)
        events, merge_finalized = conn.execute(
            'SELECT COUNT(*), SUM(event_type = ?) FROM events',
            (EventType.merge_finalized.value,),
        ).fetchone()
    assert events >= 300_000 and merge_finalized >= 2_500, (
        f'B10 needs >= 300,000 events and >= 2,500 merge_finalized rows; '
        f'seeded {events} and {merge_finalized}'
    )
    assert merge_finalized == _MERGE_FINALIZED_ROWS, (merge_finalized, _MERGE_FINALIZED_ROWS)
    header_versions_after_seed = _header_versions(db)
    store = EventStore(db, 'run-current')
    seeded = _SeededStore(
        store=store, events=events, merge_finalized=merge_finalized,
        written_bytes=_bytes_this_process_wrote() - before, store_bytes=db.stat().st_size,
        header_versions_after_seed=header_versions_after_seed,
    )
    with _held_open(db):
        yield seeded


def test_b10_seeding_writes_the_store_once(production_sized_store: _SeededStore) -> None:
    seeded = production_sized_store
    ratio = seeded.written_bytes / seeded.store_bytes
    assert seeded.written_bytes <= _WRITE_AMPLIFICATION_BOUND * seeded.store_bytes, (
        f'seeding wrote {seeded.written_bytes} bytes for a {seeded.store_bytes}-byte store, '
        f'{ratio:.2f}x against a bound of {_WRITE_AMPLIFICATION_BOUND}x'
    )


def test_b10_seed_hands_over_a_wal_store(production_sized_store: _SeededStore) -> None:
    versions = production_sized_store.header_versions_after_seed
    assert versions == _WAL_HEADER_VERSIONS, (
        f'the seed left runs.db with header versions {versions}, not {_WAL_HEADER_VERSIONS} (WAL); '
        "EventStore(db, 'run-current') must then switch the store back to WAL, "
        'which fsyncs the pages the unsynced seed left dirty'
    )


@dataclass(frozen=True)
class _Read:
    """One EventStore call, replayable against the store it was recorded on."""

    method: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]

    def issue(self, store: EventStore) -> object:
        return getattr(store, self.method)(*self.args, **self.kwargs)


class _CrossRunReadRecorder:
    """Stands in for an EventStore: forwards every attribute, recording each cross_run=True call."""

    def __init__(self, store: EventStore) -> None:
        self._store = store
        self.reads: list[_Read] = []

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._store, name)
        if not callable(attribute):
            return attribute

        def forwarded(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get('cross_run') is True:
                self.reads.append(_Read(name, args, MappingProxyType(dict(kwargs))))
            return attribute(*args, **kwargs)

        return forwarded


async def _poll_recording_cross_run_reads(
    store: EventStore, escalations: Path, key: Mapping[str, str],
) -> tuple[dict[str, Any], tuple[_Read, ...]]:
    """The real merge_status's answer to *key* over *store*, and the cross-run reads it issued."""
    recorder = _CrossRunReadRecorder(store)
    server = create_server(
        EscalationQueue(escalations), event_store=recorder, startup_sweep=False,
    )
    tool = await server.get_tool('merge_status')
    assert isinstance(tool, FunctionTool), tool
    response = await tool.fn(**key)
    return response, tuple(recorder.reads)


def _newest_row_of_task(n: int) -> str:
    return _request_id(max(m for m in range(_MERGE_FINALIZED_ROWS) if _task_id(m) == _task_id(n)))


@dataclass(frozen=True)
class _Shape:
    """One poll, and the request id its last_outcome carries (None: the poll misses every run)."""

    key: str
    value: str
    last_outcome_request_id: str | None


_FIRST_ABSORBING = _ABSORBING_EVERY - 1
_FIRST_TRAIN_MEMBER = _TRAIN_MEMBER_EVERY - 1

_SHAPES: Mapping[str, _Shape] = MappingProxyType({
    'request_id_miss': _Shape('request_id', _ABSENT, None),
    'branch_miss': _Shape('branch', _ABSENT, None),
    'task_id_miss': _Shape('task_id', _ABSENT, None),
    'oldest_row_hit': _Shape('request_id', _request_id(0), _request_id(0)),
    'absorbed_loser_hit': _Shape(
        'request_id', _loser_id(_FIRST_ABSORBING), _request_id(_FIRST_ABSORBING),
    ),
    'train_id_hit': _Shape(
        'request_id', _train_id(_FIRST_TRAIN_MEMBER), _request_id(_FIRST_TRAIN_MEMBER),
    ),
    'branch_hit': _Shape('branch', _task_id(0), _newest_row_of_task(0)),
    'task_id_hit': _Shape('task_id', _task_id(1), _newest_row_of_task(1)),
})


def _replay(store: EventStore, reads: tuple[_Read, ...]) -> list[object]:
    return [read.issue(store) for read in reads]


def _replay_durations_ms(store: EventStore, reads: tuple[_Read, ...], samples: int) -> list[float]:
    """Replays *reads* *samples* times back to back, timing each replay on the wall clock."""
    durations_ms: list[float] = []
    for _ in range(samples):
        start = time.perf_counter()
        _replay(store, reads)
        durations_ms.append((time.perf_counter() - start) * 1000.0)
    return durations_ms


async def _recorded_reads(store: EventStore, shape: str, escalations: Path) -> tuple[_Read, ...]:
    """The cross-run reads merge_status issues for *shape*'s poll over *store*, its answer checked."""
    spec = _SHAPES[shape]
    hit = spec.last_outcome_request_id is not None
    response, reads = await _poll_recording_cross_run_reads(
        store, escalations, {spec.key: spec.value},
    )
    assert reads, f'{shape}: merge_status issued no cross-run read: {response}'
    assert response['state'] == (MergeState.stale_record if hit else MergeState.no_record), (
        shape, response,
    )
    last = response['last_outcome']
    assert (None if last is None else last['request_id']) == spec.last_outcome_request_id, (
        shape, response,
    )
    replayed = _replay(store, reads)
    assert any(replayed) is hit, (shape, replayed)
    return reads


@dataclass(frozen=True)
class _IssuedSelect:
    """The one SELECT a recorded read ran on the store, and the parameters it bound."""

    read: _Read
    sql: str
    params: tuple[Any, ...]

    def plan(self, conn: sqlite3.Connection) -> str:
        return ' | '.join(
            row[3] for row in conn.execute(f'EXPLAIN QUERY PLAN {self.sql}', self.params)
        )


def _selects_issued(
    store: EventStore, reads: tuple[_Read, ...], monkeypatch: pytest.MonkeyPatch,
) -> tuple[_IssuedSelect, ...]:
    """Replays each of *reads* alone, pairing it with the one SELECT it ran on *store*'s database."""
    statements: list[tuple[str, tuple[Any, ...]]] = []
    connect = sqlite3.connect

    class Recording(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            statements.append((sql, tuple(parameters)))
            return super().execute(sql, parameters)

    def recording(database: str | os.PathLike[str], *args: Any, **kwargs: Any) -> sqlite3.Connection:
        if Path(database) != store.db_path:
            return connect(database, *args, **kwargs)
        return connect(database, *args, factory=Recording, **kwargs)

    issued: list[_IssuedSelect] = []
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', recording)
        for read in reads:
            statements.clear()
            read.issue(store)
            selects = [
                (sql, params) for sql, params in statements
                if sql.lstrip().upper().startswith('SELECT')
            ]
            assert len(selects) == 1, (read, statements)
            issued.append(_IssuedSelect(read, *selects[0]))
    return tuple(issued)


def _plans_off_a_partial_index(
    db_path: Path, selects: Iterable[_IssuedSelect],
) -> list[tuple[_Read, str]]:
    """Each read whose SELECT does not SEARCH events through a partial ``idx_mf_*`` index, with its plan."""
    with closing(sqlite3.connect(db_path)) as conn:
        partial = {
            name for (name,) in conn.execute(
                "SELECT name FROM pragma_index_list('events') WHERE partial AND name GLOB 'idx_mf_*'",
            )
        }
        planned = [(select.read, select.plan(conn)) for select in selects]
    return [
        (read, plan) for read, plan in planned
        if not any(plan.startswith(f'SEARCH events USING INDEX {name} (') for name in partial)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', sorted(_SHAPES))
async def test_b10_cross_run_lookup_median_is_under_50_ms(
    production_sized_store: _SeededStore, shape: str, tmp_path: Path,
) -> None:
    seeded = production_sized_store
    reads = await _recorded_reads(seeded.store, shape, tmp_path / 'escalations')
    durations_ms = _replay_durations_ms(seeded.store, reads, _SAMPLES)
    median_ms = statistics.median(durations_ms)
    assert median_ms < _BOUND_MS, (
        f'{shape}: median {median_ms:.2f} ms (max {max(durations_ms):.2f} ms) of {_SAMPLES} '
        f'wall-clock replays of {len(reads)} read(s) on a store of {seeded.events} events / '
        f'{seeded.merge_finalized} merge_finalized rows; load average {os.getloadavg()}'
    )


@pytest.mark.asyncio
async def test_b10_a_replayed_read_neither_creates_nor_unlinks_the_wal_files(
    production_sized_store: _SeededStore, tmp_path: Path,
) -> None:
    store = production_sized_store.store
    reads = await _recorded_reads(store, 'request_id_miss', tmp_path / 'escalations')
    before = _wal_file_inodes(store.db_path)
    _replay(store, reads)
    after = _wal_file_inodes(store.db_path)
    assert sorted(before) == ['runs.db-shm', 'runs.db-wal'] and after == before, (
        f'-wal/-shm inodes before a replay {before}, after it {after}. '
        "Production's orchestrator holds runs.db open, so a cross-run read's close "
        'neither checkpoints nor unlinks those files; B10 must time the read in that '
        'state, not per-read file creation'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', sorted(_SHAPES))
async def test_b10_every_cross_run_read_searches_a_partial_index(
    production_sized_store: _SeededStore, shape: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeded = production_sized_store
    reads = await _recorded_reads(seeded.store, shape, tmp_path / 'escalations')
    selects = _selects_issued(seeded.store, reads, monkeypatch)
    assert _plans_off_a_partial_index(seeded.store.db_path, selects) == [], shape


@pytest.mark.asyncio
@pytest.mark.parametrize(('shape', 'dropped', 'served_read'), [
    ('request_id_miss', 'idx_mf_request_id', 'latest_merge_finalized'),
    ('request_id_miss', 'idx_mf_absorbs', 'merge_finalized_absorbing'),
    ('request_id_miss', 'idx_mf_superseded_by', 'merge_finalized_superseded_by'),
    ('branch_miss', 'idx_mf_branch', 'latest_merge_finalized'),
    ('task_id_miss', 'idx_mf_task_id', 'latest_merge_finalized'),
])
async def test_b10_index_check_flags_the_read_whose_partial_index_is_dropped(
    shape: str, dropped: str, served_read: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = EventStore(tmp_path / 'runs.db', 'run-current')
    reads = await _recorded_reads(store, shape, tmp_path / 'escalations')
    selects = _selects_issued(store, reads, monkeypatch)
    assert _plans_off_a_partial_index(store.db_path, selects) == []
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute(f'DROP INDEX {dropped}')
        conn.commit()
    off = _plans_off_a_partial_index(store.db_path, selects)
    assert [read.method for read, _ in off] == [served_read], off
