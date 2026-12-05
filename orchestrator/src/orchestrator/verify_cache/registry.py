"""The derived-state store of recorded verify greens: deleting its file is a
cold start, never an error (plans/verify-result-cache-prd.md § Registry)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple, TypeVar

from shared.project_layout import orchestrator_data_dir
from shared.sqlite_sync_base import apply_full_durability_pragmas_sync

from orchestrator.verify_cache.keys import RecordedInputs, UnitKey
from orchestrator.verify_cache.wire import typed_field, wire_fields
from orchestrator.verify_evidence import UnitTier, per_test_unit_id

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

#: I5: the cache is disabled only on the evidence of at least this many leaks.
MIN_DISABLING_LEAKS = 2

#: What a damaged file or a row breaking an invariant raises while being read or written.
_UNREADABLE = (sqlite3.Error, OSError, RuntimeError, ValueError, TypeError, KeyError)

_ENTRY_COLUMNS = (
    'entry_id, unit_id, key, tier, spec_hash, inputs, evidence_event_id, run_id, sha, recorded_at'
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id TEXT NOT NULL,
    key TEXT NOT NULL,
    tier TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    inputs TEXT NOT NULL,
    evidence_event_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    sha TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE (unit_id, key)
);
CREATE INDEX IF NOT EXISTS entries_by_key ON entries (key);
CREATE INDEX IF NOT EXISTS entries_by_unit_recency ON entries (unit_id, recorded_at);
CREATE TABLE IF NOT EXISTS consumed (
    landing_sha TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    unit_id TEXT NOT NULL,
    key TEXT NOT NULL,
    tier TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    inputs TEXT NOT NULL,
    evidence_event_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    sha TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    consumed_at TEXT NOT NULL,
    PRIMARY KEY (landing_sha, entry_id)
);
CREATE TABLE IF NOT EXISTS recordings (
    module TEXT NOT NULL,
    nodeid TEXT NOT NULL,
    test_file TEXT NOT NULL,
    test_file_oid TEXT NOT NULL,
    conftest_chain TEXT NOT NULL,
    reads TEXT NOT NULL,
    import_set TEXT NOT NULL,
    interpreter TEXT,
    uv_lock_blob TEXT,
    sha TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (module, nodeid)
);
CREATE TABLE IF NOT EXISTS path_sets (
    digest TEXT PRIMARY KEY,
    paths TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    disabled_until TEXT,
    reason TEXT,
    streak INTEGER NOT NULL,
    leaks TEXT NOT NULL,
    updated_at TEXT
);
"""


class RegistryError(RuntimeError):
    """The registry file at *path* could not be read or written; *cause* says why."""

    def __init__(self, path: Path, cause: str) -> None:
        super().__init__(f'verify-cache registry {path}: {cause}')
        self.path = path
        self.cause = cause


def registry_db_path(project_root: Path) -> Path:
    return orchestrator_data_dir(project_root) / 'verify_cache.db'


@dataclass(frozen=True)
class Entry:
    """One recorded green; its key fields obey every UnitKey invariant."""

    entry_id: int
    unit_id: str
    key: str
    tier: UnitTier
    spec_hash: str
    inputs: tuple[tuple[str, str], ...]
    evidence_event_id: int
    run_id: str
    sha: str
    recorded_at: datetime

    def __post_init__(self) -> None:
        UnitKey(self.unit_id, self.tier, self.key, self.spec_hash, self.inputs)
        _require_aware('entry.recorded_at', self.recorded_at)

    @property
    def candidate(self) -> Candidate:
        return Candidate(self.unit_id, self.key, self.entry_id, self.evidence_event_id)


@dataclass(frozen=True)
class Candidate:
    """A recorded green as a remote verify decides against it (plans/verify-result-cache-prd.md A5)."""

    unit_id: str
    key: str
    entry_id: int
    evidence_event_id: int

    def to_wire(self) -> dict[str, Any]:
        return {
            'unit_id': self.unit_id, 'key': self.key,
            'entry_id': self.entry_id, 'evidence_event_id': self.evidence_event_id,
        }

    @classmethod
    def from_wire(cls, raw: object, *, where: str = 'Candidate') -> Candidate:
        """The candidate *raw* encodes; TypeError naming the field it breaks."""
        fields = wire_fields(raw, _CANDIDATE_FIELDS, where)
        return cls(
            unit_id=typed_field(fields, 'unit_id', str, where),
            key=typed_field(fields, 'key', str, where),
            entry_id=typed_field(fields, 'entry_id', int, where),
            evidence_event_id=typed_field(fields, 'evidence_event_id', int, where),
        )


_CANDIDATE_FIELDS = frozenset(f.name for f in dataclasses.fields(Candidate))


@dataclass(frozen=True)
class TestRecording:
    """What one test of *module* read when it last ran green at *sha*, and the
    interpreter and uv.lock blob it ran under (verify_cache/recording.py)."""

    module: str
    nodeid: str
    inputs: RecordedInputs
    interpreter: str | None
    uv_lock_blob: str | None
    sha: str
    recorded_at: datetime

    def __post_init__(self) -> None:
        _require_aware('recording.recorded_at', self.recorded_at)
        if not self.module:
            raise ValueError(f'recording.module is empty for {self.nodeid!r}')
        if '::' not in self.nodeid:
            raise ValueError(f"recording.nodeid {self.nodeid!r} names no test ('::')")

    @property
    def unit_id(self) -> str:
        return per_test_unit_id(self.nodeid)


@dataclass(frozen=True)
class KillSwitch:
    """The kill switch's window alone, as a remote verify is shipped it."""

    disabled_until: datetime | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        _require_aware('kill_switch.disabled_until', self.disabled_until)
        if self.disabled_until is not None and not self.reason:
            raise ValueError(f'kill_switch.disabled_until is set but reason is {self.reason!r}')

    def is_disabled(self, now: datetime) -> bool:
        return self.disabled_until is not None and now < self.disabled_until


@dataclass(frozen=True)
class PolicyState:
    """The kill switch and its leak streak (I5). Built at write and again at
    read, so a hand-edited row fails with the writer's message."""

    disabled_until: datetime | None = None
    reason: str | None = None
    streak: int = 0
    leaks: tuple[str, ...] = ()
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_aware('policy_state.disabled_until', self.disabled_until)
        _require_aware('policy_state.updated_at', self.updated_at)
        if self.streak < 0:
            raise ValueError(f'policy_state.streak must be >= 0, got {self.streak}')
        if self.disabled_until is None:
            return
        if not self.reason:
            raise ValueError(f'policy_state.disabled_until is set but reason is {self.reason!r}')
        if len(self.leaks) < MIN_DISABLING_LEAKS:
            raise ValueError(
                f'policy_state.disabled_until needs >= {MIN_DISABLING_LEAKS} leak records, got {self.leaks!r}',
            )

    def is_disabled(self, now: datetime) -> bool:
        return self.kill_switch.is_disabled(now)

    @property
    def kill_switch(self) -> KillSwitch:
        return KillSwitch(self.disabled_until, self.reason)


@dataclass(frozen=True)
class RegistryView:
    """The entries recorded for a verify's keys, by ``(unit_id, key)``, and the policy row.
    A remote verify's view holds shipped Candidates, and is *truncated* when the
    dispatcher shipped fewer greens than it holds."""

    entries: Mapping[tuple[str, str], Entry | Candidate]
    policy: PolicyState | KillSwitch
    truncated: bool = False


class Pruned(NamedTuple):
    entries: int
    consumed: int


@dataclass(frozen=True)
class RegistrySummary:
    path: Path
    exists: bool
    entries_by_tier: Mapping[UnitTier, int]
    consumed: int
    policy: PolicyState = field(default_factory=PolicyState)
    recordings_by_module: Mapping[str, int] = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Registry:
    """Async access to one registry file; each method is one thread hop over one
    connection, so a verify's reads never block the event loop (I7)."""

    def __init__(
        self, db_path: Path, *, busy_timeout_ms: int = 5000, clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._db_path = db_path
        self._busy_timeout_ms = busy_timeout_ms
        self._clock = clock

    @property
    def path(self) -> Path:
        return self._db_path

    async def view(self, keys: Iterable[UnitKey]) -> RegistryView:
        return await self.view_of((key.unit_id, key.key) for key in keys)

    async def view_of(self, pairs: Iterable[tuple[str, str]]) -> RegistryView:
        """The live entry of each present ``(unit_id, key)`` in *pairs*, and the policy row."""
        wanted = list(pairs)
        return await self._call(lambda conn: _view(conn, wanted))

    async def candidates(self, unit_ids: Sequence[str], *, per_unit: int) -> tuple[Candidate, ...]:
        """The *per_unit* most recently recorded greens of each of *unit_ids*,
        most recent first, from any host (A6)."""
        if not unit_ids:
            return ()
        wanted = list(unit_ids)
        return await self._call(lambda conn: _candidates(conn, wanted, per_unit))

    async def record_green(self, key: UnitKey, *, evidence_event_id: int, run_id: str, sha: str) -> Entry:
        recorded = await self.record_greens((key,), evidence_event_id=evidence_event_id, run_id=run_id, sha=sha)
        return recorded[0]

    async def record_greens(
        self, keys: Iterable[UnitKey], *, evidence_event_id: int, run_id: str, sha: str,
    ) -> tuple[Entry, ...]:
        """Record a green for each of *keys*, in one transaction stamped with
        one recorded_at; their entries in input order. No keys opens no store."""
        batch = tuple(keys)
        if not batch:
            return ()
        now = self._clock()
        return await self._call(
            lambda conn: tuple(_record_green(conn, key, evidence_event_id, run_id, sha, now) for key in batch),
        )

    async def consume(self, landing_sha: str, entries: Iterable[Entry]) -> None:
        consumed, now = tuple(entries), self._clock()
        await self._call(lambda conn: _consume(conn, landing_sha, consumed, now))

    async def consumed_for(self, landing_sha: str) -> tuple[Entry, ...]:
        return await self._call(lambda conn: _consumed_for(conn, landing_sha))

    async def evict_key(self, key: str, reason: str) -> int:
        removed = await self._call(lambda conn: conn.execute('DELETE FROM entries WHERE key = ?', (key,)).rowcount)
        logger.warning('verify_cache.evict key=%s entries=%d reason=%s', key, removed, reason)
        return removed

    async def prune(self, *, entries_recorded_before: datetime, consumed_before: datetime) -> Pruned:
        """Delete greens last recorded before *entries_recorded_before*, and
        consumption records older than *consumed_before* (the audit horizon).
        A pruned green is re-earned by the next run of its unit."""
        _require_aware('entries_recorded_before', entries_recorded_before)
        _require_aware('consumed_before', consumed_before)
        pruned = await self._call(lambda conn: _prune(conn, entries_recorded_before, consumed_before))
        logger.info('verify_cache.prune entries=%d consumed=%d', pruned.entries, pruned.consumed)
        return pruned

    async def replace_module_recordings(self, module: str, recordings: Iterable[TestRecording]) -> int:
        """Replace every recording of *module* with *recordings*, in one
        transaction stamped with one recorded_at; the count written."""
        rows = tuple(recordings)
        for recording in rows:
            if recording.module != module:
                raise ValueError(f'recording {recording.nodeid!r} is of module {recording.module!r}, not {module!r}')
        now = self._clock()
        return await self._call(lambda conn: _replace_module_recordings(conn, module, rows, now))

    async def test_recordings(
        self, module: str, nodeids: Iterable[str] | None = None,
    ) -> Mapping[str, TestRecording]:
        """*module*'s recordings by nodeid, only those of *nodeids* when given."""
        wanted = None if nodeids is None else frozenset(nodeids)
        return await self._call(lambda conn: _test_recordings(conn, module, wanted))

    async def policy_state(self) -> PolicyState:
        return await self._call(_policy_state)

    async def write_policy_state(self, state: PolicyState) -> None:
        """Replace the policy row. The sanctioned writers are verify_cache/audit.py::apply and ::enable (I5)."""
        await self._call(lambda conn: _write_policy_state(conn, state))

    async def summary(self) -> RegistrySummary:
        """Counts for an operator; reads only, and never creates a missing file."""
        return await asyncio.to_thread(self._summary)

    async def _call(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        return await asyncio.to_thread(self._in_connection, operation)

    def _in_connection(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        try:
            conn = _open(self._db_path, self._busy_timeout_ms)
            try:
                with conn:
                    return operation(conn)
            finally:
                conn.close()
        except _UNREADABLE as exc:
            raise RegistryError(self._db_path, str(exc)) from exc

    def _summary(self) -> RegistrySummary:
        if not self._db_path.exists():
            return RegistrySummary(self._db_path, False, dict.fromkeys(UnitTier, 0), 0)
        try:
            conn = sqlite3.connect(f'{self._db_path.absolute().as_uri()}?mode=ro', uri=True)
            try:
                conn.execute(f'PRAGMA busy_timeout={self._busy_timeout_ms}')
                return _summarize(conn, self._db_path)
            finally:
                conn.close()
        except _UNREADABLE as exc:
            raise RegistryError(self._db_path, str(exc)) from exc


def _open(db_path: Path, busy_timeout_ms: int) -> sqlite3.Connection:
    """A connection with the durability pragmas and the schema; closed if either fails."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        apply_full_durability_pragmas_sync(conn, busy_timeout_ms=busy_timeout_ms)
        conn.executescript(_SCHEMA)
    except BaseException:
        conn.close()
        raise
    return conn


def _view(conn: sqlite3.Connection, wanted: list[tuple[str, str]]) -> RegistryView:
    entries = {}
    for unit_id, key in wanted:
        row = conn.execute(
            f'SELECT {_ENTRY_COLUMNS} FROM entries WHERE unit_id = ? AND key = ?', (unit_id, key),
        ).fetchone()
        if row is not None:
            entries[(unit_id, key)] = _entry(row)
    return RegistryView(MappingProxyType(entries), _policy_state(conn))


def _candidates(conn: sqlite3.Connection, unit_ids: list[str], per_unit: int) -> tuple[Candidate, ...]:
    placeholders = ', '.join('?' * len(unit_ids))
    rows = conn.execute(
        'SELECT unit_id, key, entry_id, evidence_event_id FROM ('
        'SELECT entry_id, unit_id, key, evidence_event_id, ROW_NUMBER() OVER ('
        'PARTITION BY unit_id ORDER BY recorded_at DESC, entry_id DESC) AS rank '
        f'FROM entries WHERE unit_id IN ({placeholders})'
        ') WHERE rank <= ? ORDER BY unit_id, rank',
        (*unit_ids, per_unit),
    ).fetchall()
    return tuple(Candidate(str(unit_id), str(key), int(entry_id), int(evidence)) for unit_id, key, entry_id, evidence in rows)


def _record_green(
    conn: sqlite3.Connection, key: UnitKey, evidence_event_id: int, run_id: str, sha: str, now: datetime,
) -> Entry:
    conn.execute(
        'INSERT INTO entries (unit_id, key, tier, spec_hash, inputs, evidence_event_id, run_id, sha, recorded_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) '
        'ON CONFLICT (unit_id, key) DO UPDATE SET evidence_event_id = excluded.evidence_event_id, '
        'run_id = excluded.run_id, sha = excluded.sha, recorded_at = excluded.recorded_at',
        (
            key.unit_id, key.key, str(key.tier), key.spec_hash, json.dumps(key.inputs),
            evidence_event_id, run_id, sha, now.isoformat(),
        ),
    )
    row = conn.execute(
        f'SELECT {_ENTRY_COLUMNS} FROM entries WHERE unit_id = ? AND key = ?', (key.unit_id, key.key),
    ).fetchone()
    return _entry(row)


def _consume(conn: sqlite3.Connection, landing_sha: str, entries: tuple[Entry, ...], now: datetime) -> None:
    conn.executemany(
        f'INSERT OR IGNORE INTO consumed (landing_sha, {_ENTRY_COLUMNS}, consumed_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                landing_sha, entry.entry_id, entry.unit_id, entry.key, str(entry.tier), entry.spec_hash,
                json.dumps(entry.inputs), entry.evidence_event_id, entry.run_id, entry.sha,
                entry.recorded_at.isoformat(), now.isoformat(),
            )
            for entry in entries
        ],
    )


def _prune(conn: sqlite3.Connection, entries_before: datetime, consumed_before: datetime) -> Pruned:
    entries = conn.execute(
        'DELETE FROM entries WHERE julianday(recorded_at) < julianday(?)', (entries_before.isoformat(),),
    ).rowcount
    consumed = conn.execute(
        'DELETE FROM consumed WHERE julianday(consumed_at) < julianday(?)', (consumed_before.isoformat(),),
    ).rowcount
    return Pruned(entries, consumed)


def _consumed_for(conn: sqlite3.Connection, landing_sha: str) -> tuple[Entry, ...]:
    rows = conn.execute(
        f'SELECT {_ENTRY_COLUMNS} FROM consumed WHERE landing_sha = ? ORDER BY entry_id', (landing_sha,),
    ).fetchall()
    return tuple(_entry(row) for row in rows)


_RECORDING_COLUMNS = (
    'module', 'nodeid', 'test_file', 'test_file_oid', 'conftest_chain', 'reads', 'import_set', 'interpreter',
    'uv_lock_blob', 'sha', 'recorded_at',
)


def _replace_module_recordings(
    conn: sqlite3.Connection, module: str, recordings: tuple[TestRecording, ...], now: datetime,
) -> int:
    """Each distinct import_time set is stored once in path_sets, since every
    test of a module shares one set of hundreds of paths."""
    import_sets = {recording.nodeid: _path_set(recording.inputs.import_time) for recording in recordings}
    conn.executemany('INSERT OR IGNORE INTO path_sets (digest, paths) VALUES (?, ?)', set(import_sets.values()))
    conn.execute('DELETE FROM recordings WHERE module = ?', (module,))
    conn.executemany(
        f'INSERT INTO recordings ({", ".join(_RECORDING_COLUMNS)}) '
        f'VALUES ({", ".join("?" * len(_RECORDING_COLUMNS))})',
        [
            (
                module, recording.nodeid, *recording.inputs.test_file,
                json.dumps([list(pair) for pair in recording.inputs.conftest_chain]),
                json.dumps(list(recording.inputs.reads)),
                import_sets[recording.nodeid][0],
                recording.interpreter, recording.uv_lock_blob, recording.sha, now.isoformat(),
            )
            for recording in recordings
        ],
    )
    conn.execute('DELETE FROM path_sets WHERE digest NOT IN (SELECT import_set FROM recordings)')
    return len(recordings)


def _path_set(paths: tuple[str, ...]) -> tuple[str, str]:
    """*paths* as a path_sets row: (sha256 of its json list, the json list)."""
    listed = json.dumps(list(paths))
    return hashlib.sha256(listed.encode()).hexdigest(), listed


def _test_recordings(
    conn: sqlite3.Connection, module: str, nodeids: frozenset[str] | None,
) -> Mapping[str, TestRecording]:
    columns = ', '.join(f'recordings.{column}' for column in _RECORDING_COLUMNS)
    rows = conn.execute(
        f'SELECT {columns}, path_sets.paths FROM recordings '
        'LEFT JOIN path_sets ON path_sets.digest = recordings.import_set WHERE recordings.module = ?',
        (module,),
    ).fetchall()
    recordings = (_test_recording(row) for row in rows)
    return MappingProxyType({
        recording.nodeid: recording
        for recording in recordings
        if nodeids is None or recording.nodeid in nodeids
    })


def _policy_state(conn: sqlite3.Connection) -> PolicyState:
    row = conn.execute(
        'SELECT disabled_until, reason, streak, leaks, updated_at FROM policy_state WHERE id = 1',
    ).fetchone()
    if row is None:
        return PolicyState()
    disabled_until, reason, streak, leaks, updated_at = row
    return PolicyState(
        disabled_until=_datetime_or_none(disabled_until),
        reason=reason,
        streak=streak,
        leaks=tuple(str(leak) for leak in json.loads(leaks)),
        updated_at=_datetime_or_none(updated_at),
    )


def _write_policy_state(conn: sqlite3.Connection, state: PolicyState) -> None:
    conn.execute(
        'INSERT INTO policy_state (id, disabled_until, reason, streak, leaks, updated_at) '
        'VALUES (1, ?, ?, ?, ?, ?) '
        'ON CONFLICT (id) DO UPDATE SET disabled_until = excluded.disabled_until, reason = excluded.reason, '
        'streak = excluded.streak, leaks = excluded.leaks, updated_at = excluded.updated_at',
        (
            _iso_or_none(state.disabled_until), state.reason, state.streak,
            json.dumps(list(state.leaks)), _iso_or_none(state.updated_at),
        ),
    )


def _summarize(conn: sqlite3.Connection, path: Path) -> RegistrySummary:
    tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    by_tier = dict.fromkeys(UnitTier, 0)
    if 'entries' in tables:
        for tier, count in conn.execute('SELECT tier, COUNT(*) FROM entries GROUP BY tier'):
            by_tier[UnitTier(tier)] = count
    consumed = conn.execute('SELECT COUNT(*) FROM consumed').fetchone()[0] if 'consumed' in tables else 0
    policy = _policy_state(conn) if 'policy_state' in tables else PolicyState()
    recordings = (
        dict(conn.execute('SELECT module, COUNT(*) FROM recordings GROUP BY module ORDER BY module'))
        if 'recordings' in tables else {}
    )
    return RegistrySummary(path, True, by_tier, consumed, policy, recordings)


def _entry(row: tuple[Any, ...]) -> Entry:
    entry_id, unit_id, key, tier, spec_hash, inputs, evidence_event_id, run_id, sha, recorded_at = row
    return Entry(
        entry_id=entry_id,
        unit_id=unit_id,
        key=key,
        tier=UnitTier(tier),
        spec_hash=spec_hash,
        inputs=tuple((str(name), str(value)) for name, value in json.loads(inputs)),
        evidence_event_id=evidence_event_id,
        run_id=run_id,
        sha=sha,
        recorded_at=datetime.fromisoformat(recorded_at),
    )


def _test_recording(row: tuple[Any, ...]) -> TestRecording:
    """A recordings row joined with its import set's paths, NULL when the set is missing."""
    (
        module, nodeid, test_file, test_file_oid, conftest_chain, reads, import_set,
        interpreter, uv_lock_blob, sha, recorded_at, import_paths,
    ) = row
    if import_paths is None:
        raise ValueError(f'recording {nodeid!r}: import set {import_set!r} is not in path_sets')
    return TestRecording(
        module=module,
        nodeid=nodeid,
        inputs=RecordedInputs(
            test_file=(str(test_file), str(test_file_oid)),
            conftest_chain=tuple((str(path), str(oid)) for path, oid in json.loads(conftest_chain)),
            reads=tuple(str(path) for path in json.loads(reads)),
            import_time=tuple(str(path) for path in json.loads(import_paths)),
        ),
        interpreter=interpreter,
        uv_lock_blob=uv_lock_blob,
        sha=sha,
        recorded_at=datetime.fromisoformat(recorded_at),
    )


def _require_aware(name: str, value: datetime | None) -> None:
    if value is not None and value.utcoffset() is None:
        raise ValueError(f'{name} must be timezone-aware, got {value}')


def _datetime_or_none(text: str | None) -> datetime | None:
    return None if text is None else datetime.fromisoformat(text)


def _iso_or_none(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()
