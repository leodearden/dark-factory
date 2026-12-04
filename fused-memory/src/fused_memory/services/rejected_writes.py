"""The record of an add_memory write a gate refused, and the ``rejected_writes`` table that keeps it.

``WriteJournal`` stores and reads these records; the gate sites reach it through
``server/rejected_write_recording.py``. This module holds the vocabulary, the
DDL, the SQL and the row codec, and imports nothing from ``write_journal``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any


class RejectingGate(StrEnum):
    """Which gate refused an add_memory write: the ``rejected_writes.gate`` vocabulary."""

    MCP_MARKUP = 'mcp_markup'
    RECON_COUNT_SNAPSHOT = 'recon_count_snapshot'
    RECON_MIXED_TEMPORAL_FRAMING = 'recon_mixed_temporal_framing'
    RECON_CONFLICTING_TASK_STATUS = 'recon_conflicting_task_status'
    FLAG_MARKER = 'flag_marker'
    RECON_LIVE_TASK_STATUS = 'recon_live_task_status'
    RECON_PREMATURE_COMPLETION = 'recon_premature_completion'
    TOPIC_CLUSTER = 'topic_cluster'
    NEAR_DUPLICATE = 'near_duplicate'


def _snapshot(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class SubmittedWrite:
    """An add_memory call's payload and scope, as the caller submitted it."""

    content: str
    category: str | None
    metadata: Mapping[str, Any] | None
    project_id: str | None
    agent_id: str | None
    session_id: str | None

    def __post_init__(self) -> None:
        if self.metadata is not None:
            object.__setattr__(self, 'metadata', _snapshot(self.metadata))

    def rejected(
        self,
        gate: RejectingGate,
        refusal: Mapping[str, Any],
        *,
        matched_memory_id: str | None = None,
        similarity: float | None = None,
    ) -> RejectedWrite:
        error_type = refusal.get('error_type')
        return RejectedWrite(
            submitted=self,
            gate=gate,
            error_type=error_type if isinstance(error_type, str) else None,
            refusal=_snapshot(refusal),
            matched_memory_id=matched_memory_id,
            similarity=similarity,
        )


@dataclass(frozen=True)
class RejectedWrite:
    """A submitted write, the gate that refused it, and what the caller was told."""

    submitted: SubmittedWrite
    gate: RejectingGate
    error_type: str | None
    refusal: Mapping[str, Any]
    matched_memory_id: str | None
    similarity: float | None


REJECTED_WRITES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rejected_writes (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    gate TEXT NOT NULL,
    error_type TEXT,
    project_id TEXT,
    agent_id TEXT,
    session_id TEXT,
    category TEXT,
    content TEXT NOT NULL,
    metadata TEXT,
    refusal TEXT,
    matched_memory_id TEXT,
    similarity REAL
);
CREATE INDEX IF NOT EXISTS idx_rw_created ON rejected_writes(created_at);
"""

INSERT_REJECTED_WRITE_SQL = (
    'INSERT INTO rejected_writes '
    '(id, created_at, gate, error_type, project_id, agent_id, session_id, category, '
    'content, metadata, refusal, matched_memory_id, similarity) '
    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
)

_JSON_COLUMNS = ('metadata', 'refusal')


def _timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec='microseconds')


def _encode_json(mapping: Mapping[str, Any] | None) -> str | None:
    return None if mapping is None else json.dumps(dict(mapping), default=repr)


def encode_rejected_write(rejected: RejectedWrite, *, recorded_at: datetime) -> tuple[Any, ...]:
    """The ``INSERT_REJECTED_WRITE_SQL`` parameters; a non-JSON value is stored as its ``repr``."""
    submitted = rejected.submitted
    return (
        str(uuid.uuid4()),
        _timestamp(recorded_at),
        rejected.gate.value,
        rejected.error_type,
        submitted.project_id,
        submitted.agent_id,
        submitted.session_id,
        submitted.category,
        submitted.content,
        _encode_json(submitted.metadata),
        _encode_json(rejected.refusal),
        rejected.matched_memory_id,
        rejected.similarity,
    )


def decode_rejected_write(row: sqlite3.Row) -> dict[str, Any]:
    """One ``rejected_writes`` row as a dict, its JSON columns decoded: the one decoder of that table."""
    decoded = dict(row)
    for column in _JSON_COLUMNS:
        if decoded[column] is not None:
            decoded[column] = json.loads(decoded[column])
    return decoded


def _window(
    since: datetime, until: datetime | None, gate: RejectingGate | None
) -> tuple[str, tuple[str, ...]]:
    clauses = ['created_at >= ?']
    params = [_timestamp(since)]
    if until is not None:
        clauses.append('created_at < ?')
        params.append(_timestamp(until))
    if gate is not None:
        clauses.append('gate = ?')
        params.append(gate.value)
    return ' AND '.join(clauses), tuple(params)


def select_rejected_writes_query(
    *, since: datetime, until: datetime | None, gate: RejectingGate | None
) -> tuple[str, tuple[str, ...]]:
    """SQL and parameters selecting the rows recorded in ``[since, until)``, oldest first."""
    where, params = _window(since, until, gate)
    return f'SELECT * FROM rejected_writes WHERE {where} ORDER BY created_at, rowid', params


def count_rejected_writes_by_gate_query(
    *, since: datetime, until: datetime | None
) -> tuple[str, tuple[str, ...]]:
    """SQL and parameters counting the rows recorded in ``[since, until)`` per gate, in gate order."""
    where, params = _window(since, until, None)
    return (
        f'SELECT gate, COUNT(*) FROM rejected_writes WHERE {where} GROUP BY gate ORDER BY gate',
        params,
    )
