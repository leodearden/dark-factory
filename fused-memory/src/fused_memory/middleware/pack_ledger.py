"""The packing sweep's ledger: plans/followup-packing-sweep-prd.md §4.3 and decision 10.

``pack_sweep.db`` records each sweep run per project, each judged proposal and the append-only
outcomes of every proposal. Every table keys on an AUTOINCREMENT id, so a ``sqlite_sequence`` row
proves the sweep has written here (INV-13). Every timestamp comes from the caller, so the sweep
and its tests share one clock. The sweep calls the ledger from ``asyncio.to_thread`` workers, so
each operation opens its own connection.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeInt
from shared.sqlite_sync_base import apply_full_durability_pragmas_sync

from fused_memory.middleware.curation_deferral import DeferReason
from fused_memory.middleware.followup_packing import PackExclusion
from fused_memory.utils.data_dir import dark_factory_data_dir

__all__ = [
    'LEDGER_FILENAME',
    'PackLedger',
    'RunMode',
    'RunRecord',
    'RunStop',
    'RunTally',
    'SweepStop',
    'default_ledger_path',
]

LEDGER_FILENAME = 'pack_sweep.db'
_BUSY_TIMEOUT_MS = 5000
_TABLES = ('runs', 'proposals', 'outcomes')

RunMode = Literal['observe', 'enforce']


class SweepStop(StrEnum):
    """Why a run stopped early, for the stops the sweep owns; the curator pool's are DeferReason."""

    CURATOR_TICKETS_PENDING = 'curator-tickets-pending'
    CURATOR_UNAVAILABLE = 'curator-unavailable'
    JUDGE_CALL_CAP = 'judge-call-cap'
    STEP_FAILED = 'step-failed'


RunStop = DeferReason | SweepStop


def default_ledger_path() -> Path:
    return dark_factory_data_dir() / LEDGER_FILENAME


class RunTally(BaseModel):
    """What one finished run saw and did. ``exclusions`` counts held members by why they were kept out."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    held: NonNegativeInt
    candidates: NonNegativeInt
    reimaged: NonNegativeInt
    judged: NonNegativeInt
    proposed: NonNegativeInt
    rejected: NonNegativeInt
    applied: NonNegativeInt
    refused: NonNegativeInt
    exclusions: Mapping[PackExclusion, NonNegativeInt]
    stopped_reason: RunStop | None
    finished_at: AwareDatetime


class RunRecord(BaseModel):
    """One run as the ledger holds it; ``tally`` is None while the run has not finished."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: int
    project_id: str
    mode: RunMode
    started_at: AwareDatetime
    tally: RunTally | None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    held INTEGER,
    candidates INTEGER,
    reimaged INTEGER,
    judged INTEGER,
    proposed INTEGER,
    rejected INTEGER,
    applied INTEGER,
    refused INTEGER,
    exclusions_json TEXT,
    stopped_reason TEXT
);
CREATE INDEX IF NOT EXISTS runs_by_project ON runs (project_id, run_id);
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs (run_id),
    project_id TEXT NOT NULL,
    pack_key TEXT NOT NULL,
    generator TEXT NOT NULL,
    key TEXT NOT NULL,
    split_from INTEGER REFERENCES proposals (proposal_id),
    survivor_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    justification TEXT NOT NULL,
    degraded TEXT,
    judge_model TEXT NOT NULL,
    harness_version TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    mode_at_proposal TEXT NOT NULL,
    members_json TEXT NOT NULL,
    union_keys_json TEXT NOT NULL,
    rewrite_json TEXT,
    items_json TEXT NOT NULL,
    rider_decline_hints_json TEXT NOT NULL,
    survivor_preimage_json TEXT,
    raw_output TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS proposals_by_project ON proposals (project_id, proposal_id);
CREATE TABLE IF NOT EXISTS outcomes (
    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
    proposal_id INTEGER NOT NULL REFERENCES proposals (proposal_id),
    state TEXT NOT NULL,
    refused_reason TEXT,
    executed_json TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS outcomes_by_proposal ON outcomes (proposal_id, outcome_id);
"""


def _stored_time(moment: datetime) -> str:
    """*moment* as UTC ISO text of fixed width, so text order is time order."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f'a ledger timestamp must be timezone-aware; got {moment.isoformat()}')
    return moment.astimezone(UTC).isoformat(timespec='microseconds')


def _read_time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _run_record(row: sqlite3.Row) -> RunRecord:
    tally = None if row['finished_at'] is None else RunTally(
        held=row['held'],
        candidates=row['candidates'],
        reimaged=row['reimaged'],
        judged=row['judged'],
        proposed=row['proposed'],
        rejected=row['rejected'],
        applied=row['applied'],
        refused=row['refused'],
        exclusions=json.loads(row['exclusions_json']),
        stopped_reason=row['stopped_reason'],
        finished_at=_read_time(row['finished_at']),
    )
    return RunRecord(
        run_id=row['run_id'],
        project_id=row['project_id'],
        mode=row['mode'],
        started_at=_read_time(row['started_at']),
        tally=tally,
    )


class PackLedger:
    """The sweep's sqlite ledger at *db_path*, created with its parent directory on construction."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """One connection, one transaction: committed on success, rolled back on an exception."""
        conn = sqlite3.connect(self._db_path)
        try:
            apply_full_durability_pragmas_sync(conn, busy_timeout_ms=_BUSY_TIMEOUT_MS)
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def start_run(self, project_id: str, mode: RunMode, *, started_at: datetime) -> int:
        with self._connection() as conn:
            cursor = conn.execute(
                'INSERT INTO runs (project_id, mode, started_at) VALUES (?, ?, ?)',
                (project_id, mode, _stored_time(started_at)),
            )
        return _inserted_id(cursor)

    def finish_run(self, run_id: int, tally: RunTally) -> None:
        with self._connection() as conn:
            row = conn.execute('SELECT finished_at FROM runs WHERE run_id = ?', (run_id,)).fetchone()
            if row is None:
                raise ValueError(f'no run {run_id} to finish')
            if row['finished_at'] is not None:
                raise ValueError(f'run {run_id} already finished at {row["finished_at"]}')
            conn.execute(
                'UPDATE runs SET finished_at = ?, held = ?, candidates = ?, reimaged = ?, '
                'judged = ?, proposed = ?, rejected = ?, applied = ?, refused = ?, '
                'exclusions_json = ?, stopped_reason = ? WHERE run_id = ?',
                (
                    _stored_time(tally.finished_at),
                    tally.held,
                    tally.candidates,
                    tally.reimaged,
                    tally.judged,
                    tally.proposed,
                    tally.rejected,
                    tally.applied,
                    tally.refused,
                    json.dumps({str(reason): n for reason, n in sorted(tally.exclusions.items())}),
                    None if tally.stopped_reason is None else str(tally.stopped_reason),
                    run_id,
                ),
            )

    def runs(self, project_id: str) -> list[RunRecord]:
        """*project_id*'s runs, oldest first."""
        with self._connection() as conn:
            rows = conn.execute(
                'SELECT * FROM runs WHERE project_id = ? ORDER BY run_id', (project_id,),
            ).fetchall()
        return [_run_record(row) for row in rows]

    def last_run_started_at(self) -> datetime | None:
        """When the latest run of any project started, or None before the first run."""
        with self._connection() as conn:
            (latest,) = conn.execute('SELECT MAX(started_at) FROM runs').fetchone()
        return None if latest is None else _read_time(latest)

    def producer_has_written(self) -> Mapping[str, bool]:
        """Per table, whether any row was ever inserted: ``sqlite_sequence``, never a row count."""
        with self._connection() as conn:
            written = {row['name'] for row in conn.execute('SELECT name FROM sqlite_sequence')}
        return {table: table in written for table in _TABLES}


def _inserted_id(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        raise RuntimeError('sqlite reported no rowid for an insert')
    return cursor.lastrowid
