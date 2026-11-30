#!/usr/bin/env python3
"""Mark the judge-written contests of the pre-marker window with ``x_contested_by_triage``.

Task 6533 made write triage stamp ``x_contested_by_triage`` beside the
``x_contested`` it writes on a contested attach, so link-heal can adjudicate a
judge-written contest while still protecting a hand-declared one
(plans/write-triage-link-healing-prd.md H1, row 2 and its amendments). Every
contest triage wrote between the write-triage flip and that marker's deploy
carries no marker, and row 2 protects it as if a caller had declared it.

The provenance rule: a child is marked only when the server's own
``add_memory`` ack for that child, archived in a Claude session transcript,
says triage routed the write as ``contested`` onto the child's live parent,
and the call that wrote it declared no attach key. Triage never runs on a
write that declares one (``write_triage.declares_attach_keys`` force-stores
it), and the ack carries ``routed`` only when triage ran, so such an ack is a
direct statement that the judge wrote the contest. Every other child is
reported and never marked.

Usage:
    python fused-memory/scripts/mark_window_triage_contests.py [--config PATH]
        [--server-url URL] [--project P ...] [--transcripts-root DIR ...]
        [--since ISO_DATETIME] [--until ISO_DATETIME] [--apply | --undo RUN]

Operator runbook:
    1. Dry run over every project, naming each project's transcript archive
       (``<project_root>/data/orchestrator/agent-transcripts``) and
       ``~/.claude/projects``. A --transcripts-root replaces the defaults, so
       name them all:
           mark_window_triage_contests.py --project dark_factory --project reify \
               --transcripts-root <dark-factory root>/data/orchestrator/agent-transcripts \
               --transcripts-root <reify root>/data/orchestrator/agent-transcripts \
               --transcripts-root ~/.claude/projects
    2. Read each project's counts: ``population`` (the unmarked window
       contests), then ``judge_proven``, ``hand_declared``,
       ``evidence_conflict``, ``unproven``, plus ``already_marked``. Only
       ``judge_proven`` children are ever marked.
    3. Re-run the same command with --apply. Every mark is ledgered in
       ``link_heal_window_contests.db`` beside link-heal's ``link_heal.db``.
    4. ``link_heal.py sweep --since 2026-10-11T10:52:09+00:00 --dry-run`` to
       see the marked links adjudicated, healed by detach only.
    5. ``--undo RUN`` (RUN may be its first 8 characters) takes the marks back,
       a mark a stopped run left ``sending`` included.

Exit codes: 0 when the run completed; 1 when a read or a mark failed, or a
failed mark stopped the run; 2 when the run was refused before it started.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import re
import sqlite3
import stat
import sys
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from shared.project_layout import agent_transcripts_dir

from fused_memory.backends.mem0_client import Mem0Backend
from fused_memory.config.schema import FusedMemoryConfig, TaskmasterConfig
from fused_memory.maintenance._utils import override_config_path
from fused_memory.maintenance.link_heal import (
    LinkImage,
    StaleField,
    apply_change,
    journal_reason,
    undo_changes,
    verification_mismatch,
)
from fused_memory.maintenance.link_heal_executor import link_heal_agent_id
from fused_memory.maintenance.link_heal_ledger import (
    LOCK_FILENAME,
    RunLock,
    RunLockHeld,
    new_run_id,
)
from fused_memory.maintenance.link_heal_store import (
    CensusFailed,
    CreatedWindow,
    LinkCensus,
    LinkHealStore,
    LiveRecord,
    MetadataChange,
    QdrantLinkCensus,
    StoreReadFailed,
    StoreUnreachable,
    ToolCaller,
    server_tool_caller,
)
from fused_memory.memory_metadata import TRIAGE_CONTESTED_METADATA_KEY
from fused_memory.models.scope import resolve_project_id
from fused_memory.server.write_triage import (
    CANONICAL_ID_KEY,
    OUTCOME_CONTESTED,
    ROUTED_KEY,
    declares_attach_keys,
)

#: An ``add_memory`` call through any MCP server name the session gave fused-memory.
ADD_MEMORY_TOOL_NAME = re.compile(r'^mcp__.+__add_memory$')

#: How an ``add_memory`` tool name ends in a JSONL line that calls it. Inside a
#: JSON string a quote is escaped, so a line merely quoting the name never holds it.
_CALL_MARKER = '__add_memory"'


@dataclass(frozen=True)
class AckSource:
    """Where an ack was archived: the transcript, the call, and when the reply came."""

    path: Path
    tool_use_id: str
    timestamp: str | None


@dataclass(frozen=True)
class AddMemoryAck:
    """One archived ``add_memory`` reply naming exactly one memory.

    ``routed`` and ``canonical_id`` are ``None`` when the reply did not carry
    them; ``caller_declares_attach`` is whether the call's own metadata set a
    key a triage attach owns.
    """

    project_id: str
    memory_id: str
    routed: str | None
    canonical_id: str | None
    caller_declares_attach: bool
    source: AckSource

    def as_dict(self) -> dict[str, Any]:
        """The evidence a mark is ledgered with."""
        return {
            'routed': self.routed,
            'canonical_id': self.canonical_id,
            'caller_declares_attach': self.caller_declares_attach,
            'path': str(self.source.path),
            'tool_use_id': self.source.tool_use_id,
            'timestamp': self.source.timestamp,
        }


AckIndex = Mapping[tuple[str, str], tuple[AddMemoryAck, ...]]


@dataclass(frozen=True)
class TranscriptScan:
    """The acks the transcripts held, and how many files vanished or could not be read."""

    acks: AckIndex
    unreadable: int


@dataclass(frozen=True)
class _PendingCall:
    project_id: str
    caller_declares_attach: bool


def index_add_memory_acks(roots: Iterable[Path], *, modified_since: datetime) -> TranscriptScan:
    """Every archived ``add_memory`` ack under *roots*, keyed by (project, memory id).

    A transcript last written before *modified_since* cannot hold an ack from
    after it, so it is not read. Live sessions and the archiver write and move
    these files while the scan runs, so one that vanishes or cannot be read is
    counted and skipped whole, never half-read.
    """
    cutoff = modified_since.timestamp()
    found: dict[tuple[str, str], list[AddMemoryAck]] = {}
    unreadable = 0
    for path in _transcripts(roots):
        try:
            file_acks = _acks_written_since(path, cutoff)
        except OSError:
            unreadable += 1
            continue
        for one in file_acks:
            found.setdefault((one.project_id, one.memory_id), []).append(one)
    acks = MappingProxyType({key: tuple(held) for key, held in found.items()})
    return TranscriptScan(acks=acks, unreadable=unreadable)


def _transcripts(roots: Iterable[Path]) -> Iterator[Path]:
    for root in roots:
        yield from sorted(root.rglob('*.jsonl'))


def _acks_written_since(path: Path, cutoff: float) -> tuple[AddMemoryAck, ...]:
    """*path*'s acks when it is a file last written at or after *cutoff*; raises OSError."""
    status = path.stat()
    if not stat.S_ISREG(status.st_mode) or status.st_mtime < cutoff:
        return ()
    return tuple(_file_acks(path))


def _file_acks(path: Path) -> Iterator[AddMemoryAck]:
    """The acks one transcript holds, each paired to the call it answers.

    Only a line naming an ``add_memory`` call, or naming a call still awaiting
    its reply, is decoded; every other tool's output is passed over unparsed.
    """
    pending: dict[str, _PendingCall] = {}
    with path.open(encoding='utf-8', errors='replace') as lines:
        for line in lines:
            entry = _json_or_none(line) if _may_concern(line, pending) else None
            if not isinstance(entry, dict):
                continue
            for block in _content_blocks(entry):
                if block.get('type') == 'tool_use':
                    _remember_call(block, pending)
                elif block.get('type') == 'tool_result':
                    call = pending.pop(str(block.get('tool_use_id')), None)
                    if call is not None:
                        yield from _ack_for(
                            block, call, path, _str_or_none(entry.get('timestamp')),
                        )


def _may_concern(line: str, pending: Mapping[str, _PendingCall]) -> bool:
    return _CALL_MARKER in line or any(tool_use_id in line for tool_use_id in pending)


def _content_blocks(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = entry.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _remember_call(block: Mapping[str, Any], pending: dict[str, _PendingCall]) -> None:
    name, call_input = block.get('name'), block.get('input')
    if not isinstance(name, str) or not ADD_MEMORY_TOOL_NAME.match(name):
        return
    if not isinstance(call_input, dict) or not isinstance(call_input.get('project_id'), str):
        return
    metadata = call_input.get('metadata')
    if isinstance(metadata, str):
        metadata = _json_or_none(metadata)
    pending[str(block.get('id'))] = _PendingCall(
        project_id=call_input['project_id'],
        caller_declares_attach=declares_attach_keys(metadata),
    )


def _ack_for(
    block: Mapping[str, Any], call: _PendingCall, path: Path, timestamp: str | None,
) -> Iterator[AddMemoryAck]:
    reply = _json_or_none(_result_text(block.get('content')))
    if not isinstance(reply, dict) or reply.get('error_type'):
        return
    memory_ids = reply.get('memory_ids')
    if not isinstance(memory_ids, list) or len(memory_ids) != 1:
        return
    (memory_id,) = memory_ids
    if not isinstance(memory_id, str):
        return
    yield AddMemoryAck(
        project_id=call.project_id,
        memory_id=memory_id,
        routed=_str_or_none(reply.get(ROUTED_KEY)),
        canonical_id=_str_or_none(reply.get(CANONICAL_ID_KEY)),
        caller_declares_attach=call.caller_declares_attach,
        source=AckSource(path=path, tool_use_id=str(block.get('tool_use_id')), timestamp=timestamp),
    )


def _result_text(content: Any) -> str:
    """A tool_result's content as one string: as given, or its text blocks joined."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ''
    return ''.join(
        str(part.get('text', ''))
        for part in content
        if isinstance(part, dict) and part.get('type') == 'text'
    )


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


class Provenance(StrEnum):
    """Where a window child's contest came from. JUDGE_PROVEN is the only class
    that permits a write; every other one is reported and never marked."""

    JUDGE_PROVEN = 'judge_proven'
    HAND_DECLARED = 'hand_declared'
    EVIDENCE_CONFLICT = 'evidence_conflict'
    UNPROVEN = 'unproven'
    ALREADY_MARKED = 'already_marked'
    NOT_CONTESTED = 'not_contested'


def classify_window_contest(record: LiveRecord, acks: Sequence[AddMemoryAck]) -> Provenance:
    """What *acks*, every archived ack for *record*, prove about its contest."""
    link = LinkImage.from_metadata(record.metadata)
    if not link.contested:
        return Provenance.NOT_CONTESTED
    if link.contested_by_triage is True:
        return Provenance.ALREADY_MARKED
    if link.contested_by_triage is not None:
        return Provenance.EVIDENCE_CONFLICT
    if not acks:
        return Provenance.UNPROVEN
    if any(one.caller_declares_attach for one in acks):
        return Provenance.HAND_DECLARED
    if all(_routes_contest_onto(one, link.parent_id) for one in acks):
        return Provenance.JUDGE_PROVEN
    return Provenance.EVIDENCE_CONFLICT


def _routes_contest_onto(one: AddMemoryAck, parent_id: str | None) -> bool:
    return one.routed == OUTCOME_CONTESTED and parent_id is not None and one.canonical_id == parent_id


#: Every class a contested child can land in, in report order.
CONTEST_CLASSES = (
    Provenance.JUDGE_PROVEN,
    Provenance.HAND_DECLARED,
    Provenance.EVIDENCE_CONFLICT,
    Provenance.UNPROVEN,
    Provenance.ALREADY_MARKED,
)

#: The classes of an unmarked window contest: the backfill's population.
UNMARKED_CLASSES = tuple(
    provenance for provenance in CONTEST_CLASSES if provenance is not Provenance.ALREADY_MARKED
)


@dataclass(frozen=True)
class Candidate:
    """One contested child of the window, with the acks its class was decided on."""

    project_id: str
    record: LiveRecord
    provenance: Provenance
    acks: tuple[AddMemoryAck, ...]


@dataclass(frozen=True)
class ProjectSurvey:
    """A project's contested window children; ``read_failed`` holds the ids no read decided."""

    project_id: str
    candidates: tuple[Candidate, ...]
    read_failed: tuple[str, ...]

    def of(self, provenance: Provenance) -> tuple[Candidate, ...]:
        return tuple(one for one in self.candidates if one.provenance is provenance)

    def counts(self) -> dict[str, int]:
        by_class = {provenance.value: len(self.of(provenance)) for provenance in CONTEST_CLASSES}
        population = sum(by_class[provenance.value] for provenance in UNMARKED_CLASSES)
        return {'population': population, **by_class, 'read_failed': len(self.read_failed)}

    def document(self) -> dict[str, Any]:
        return {
            'counts': self.counts(),
            'children': {
                provenance.value: [one.record.memory_id for one in self.of(provenance)]
                for provenance in CONTEST_CLASSES
            },
        }


async def survey(
    store: LinkHealStore,
    census: LinkCensus,
    projects: Sequence[str],
    window: CreatedWindow,
    acks: AckIndex,
) -> tuple[ProjectSurvey, ...]:
    """Every contested child each project created in *window*, classified against *acks*."""
    return tuple([await _survey_project(store, census, project, window, acks) for project in projects])


async def _survey_project(
    store: LinkHealStore, census: LinkCensus, project_id: str, window: CreatedWindow, acks: AckIndex,
) -> ProjectSurvey:
    candidates: list[Candidate] = []
    read_failed: list[str] = []
    for memory_id in await census.linked_ids(project_id, window):
        try:
            record = await store.read(project_id, memory_id)
        except StoreReadFailed:
            read_failed.append(memory_id)
            continue
        if record is None:
            continue
        found = acks.get((project_id, memory_id), ())
        provenance = classify_window_contest(record, found)
        if provenance is not Provenance.NOT_CONTESTED:
            candidates.append(Candidate(project_id, record, provenance, found))
    return ProjectSurvey(project_id, tuple(candidates), tuple(read_failed))


class Refused(Exception):
    """A run refused before it started."""


class RunMode(StrEnum):
    DRY_RUN = 'dry_run'
    APPLY = 'apply'
    UNDO = 'undo'


class MarkState(StrEnum):
    """Where one planned write stands. A mark is ``not_attempted`` until its write
    is sent and ``sending`` from then until its outcome is ledgered, so a run
    stopped mid-write leaves ``sending`` on the one write that may have landed."""

    APPLIED = 'applied'
    SKIPPED_STALE = 'skipped_stale'
    FAILED = 'failed'
    NOT_ATTEMPTED = 'not_attempted'
    SENDING = 'sending'
    UNDONE = 'undone'


#: The marks an undo takes back: every one whose write landed or may have.
UNDOABLE_STATES = (MarkState.APPLIED, MarkState.SENDING)


#: The one write a mark makes, and the one an undo takes back.
MARKER_CHANGE = MetadataChange.patch_only({TRIAGE_CONTESTED_METADATA_KEY: True})
MARK_ACTION = 'mark_triage_contest'
UNDO_ACTION = 'undo_mark_triage_contest'


@dataclass(frozen=True)
class MarkRow:
    """An applied mark as the ledger holds it."""

    mark_id: int
    project_id: str
    child_id: str
    evidence: tuple[Mapping[str, Any], ...]
    pre: LinkImage
    post: LinkImage
    child_sha256: str


@dataclass(frozen=True)
class PlannedMark:
    """One write of a run: the link keys the child must show before, and after.

    ``undoes`` names the applied mark an undo write takes back. A mark rests on
    the text the survey read, so its corroboration checks that text too; an
    undo restores the link keys whatever the text became.
    """

    project_id: str
    child_id: str
    pre: LinkImage
    post: LinkImage
    change: MetadataChange
    child_sha256: str
    evidence: tuple[Mapping[str, Any], ...]
    undoes: int | None = None

    @classmethod
    def of(cls, candidate: Candidate) -> PlannedMark:
        pre = LinkImage.from_metadata(candidate.record.metadata)
        return cls(
            project_id=candidate.project_id,
            child_id=candidate.record.memory_id,
            pre=pre,
            post=apply_change(pre, MARKER_CHANGE),
            change=MARKER_CHANGE,
            child_sha256=candidate.record.text_sha256,
            evidence=tuple(one.as_dict() for one in candidate.acks),
        )

    @classmethod
    def undoing(cls, row: MarkRow) -> PlannedMark:
        changes = undo_changes(row.post, row.pre)
        if len(changes) != 1:
            raise Refused(f'mark {row.mark_id} cannot be taken back by one write: {changes}')
        return cls(
            project_id=row.project_id,
            child_id=row.child_id,
            pre=row.post,
            post=row.pre,
            change=changes[0],
            child_sha256=row.child_sha256,
            evidence=row.evidence,
            undoes=row.mark_id,
        )

    @property
    def action(self) -> str:
        return MARK_ACTION if self.undoes is None else UNDO_ACTION

    @property
    def rests_on_text(self) -> bool:
        return self.undoes is None


@dataclass(frozen=True)
class MarkOutcome:
    state: MarkState
    detail: str | None = None


LEDGER_FILENAME = 'link_heal_window_contests.db'

_LEDGER_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    mode TEXT NOT NULL CHECK (mode IN ({', '.join(repr(m.value) for m in RunMode)})),
    undo_of TEXT,
    since TEXT,
    until TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    counts_json TEXT
);
CREATE TABLE IF NOT EXISTS marks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    project_id TEXT NOT NULL,
    child_id TEXT NOT NULL,
    ack_json TEXT NOT NULL,
    pre_image_json TEXT NOT NULL,
    post_image_json TEXT NOT NULL,
    child_sha256 TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ({', '.join(repr(s.value) for s in MarkState)})),
    detail TEXT,
    undoes INTEGER REFERENCES marks(id),
    at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class WindowContestLedger:
    """The backfill's own record of its runs and of every mark it wrote or took back."""

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_LEDGER_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def start_run(
        self, mode: RunMode, *, window: CreatedWindow | None = None, undo_of: str | None = None,
    ) -> str:
        run_id = new_run_id()
        with self._conn:
            self._conn.execute(
                'INSERT INTO runs (run_id, mode, undo_of, since, until, started_at) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (
                    run_id, mode.value, undo_of,
                    None if window is None else window.since.isoformat(),
                    None if window is None else window.until.isoformat(),
                    _now_iso(),
                ),
            )
        return run_id

    def finish_run(
        self,
        run_id: str,
        *,
        projects: Mapping[str, Mapping[str, int]] | None = None,
        marks: Mapping[str, int] | None = None,
    ) -> None:
        """Close *run_id* with its survey counts by project and its mark tallies,
        each kept under its own key in ``counts_json`` whatever the run's mode."""
        counts = {'projects': projects, 'marks': marks}
        kept = {key: value for key, value in counts.items() if value is not None}
        with self._conn:
            self._conn.execute(
                'UPDATE runs SET finished_at = ?, counts_json = ? WHERE run_id = ?',
                (_now_iso(), json.dumps(kept, sort_keys=True), run_id),
            )

    def add_mark(self, run_id: str, mark: PlannedMark) -> int:
        """Ledger *mark* as not yet attempted, before its write is sent; its row id."""
        with self._conn:
            cursor = self._conn.execute(
                'INSERT INTO marks (run_id, project_id, child_id, ack_json, pre_image_json, '
                'post_image_json, child_sha256, state, undoes, at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    run_id, mark.project_id, mark.child_id,
                    json.dumps(list(mark.evidence), sort_keys=True),
                    _image_json(mark.pre), _image_json(mark.post), mark.child_sha256,
                    MarkState.NOT_ATTEMPTED.value, mark.undoes, _now_iso(),
                ),
            )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def runs_matching(self, run_ref: str) -> list[tuple[str, RunMode]]:
        """The (run id, mode) of every run whose id is or starts with *run_ref*."""
        rows = self._conn.execute(
            'SELECT run_id, mode FROM runs WHERE substr(run_id, 1, ?) = ? ORDER BY id',
            (len(run_ref), run_ref),
        ).fetchall()
        return [(row['run_id'], RunMode(row['mode'])) for row in rows]

    def undoable_marks(self, run_id: str) -> list[MarkRow]:
        """*run_id*'s marks in an :data:`UNDOABLE_STATES` state, oldest first."""
        rows = self._conn.execute(
            'SELECT * FROM marks WHERE run_id = ? AND state IN (?, ?) ORDER BY id',
            (run_id, *(state.value for state in UNDOABLE_STATES)),
        ).fetchall()
        return [
            MarkRow(
                mark_id=row['id'],
                project_id=row['project_id'],
                child_id=row['child_id'],
                evidence=tuple(json.loads(row['ack_json'])),
                pre=_image(row['pre_image_json']),
                post=_image(row['post_image_json']),
                child_sha256=row['child_sha256'],
            )
            for row in rows
        ]

    def set_mark_state(self, mark_id: int, state: MarkState, detail: str | None) -> None:
        with self._conn:
            self._conn.execute(
                'UPDATE marks SET state = ?, detail = ?, at = ? WHERE id = ?',
                (state.value, detail, _now_iso(), mark_id),
            )


def _image_json(image: LinkImage) -> str:
    return json.dumps(image.as_dict(), sort_keys=True)


def _image(text: str) -> LinkImage:
    return LinkImage.from_metadata(json.loads(text))


#: The states an apply run's marks end in, in report order.
APPLY_STATES = (
    MarkState.APPLIED, MarkState.SKIPPED_STALE, MarkState.FAILED, MarkState.NOT_ATTEMPTED,
)


async def apply_marks(
    store: LinkHealStore,
    ledger: WindowContestLedger,
    run_id: str,
    candidates: Iterable[Candidate],
) -> dict[str, int]:
    """Mark every JUDGE_PROVEN candidate, stopping at the first failed one; the tallies."""
    planned = [
        PlannedMark.of(one) for one in candidates if one.provenance is Provenance.JUDGE_PROVEN
    ]
    return await _write_marks(store, ledger, run_id, planned)


async def undo_marks(
    store: LinkHealStore, ledger: WindowContestLedger, undo_run_id: str, apply_run: str,
) -> dict[str, int]:
    """Take back every mark *apply_run* may still have in place; the tallies.

    Each undo corroborates that the child still carries the mark first, so a
    ``sending`` mark whose write never landed is skipped stale, not written."""
    planned = [PlannedMark.undoing(row) for row in ledger.undoable_marks(apply_run)]
    return await _write_marks(store, ledger, undo_run_id, planned)


async def _write_marks(
    store: LinkHealStore, ledger: WindowContestLedger, run_id: str, planned: Sequence[PlannedMark],
) -> dict[str, int]:
    mark_ids = [ledger.add_mark(run_id, mark) for mark in planned]
    tallies = dict.fromkeys((state.value for state in APPLY_STATES), 0)
    stopped = False
    for mark, mark_id in zip(planned, mark_ids, strict=True):
        outcome = (
            MarkOutcome(MarkState.NOT_ATTEMPTED) if stopped
            else await _mark(store, ledger, run_id, mark, mark_id)
        )
        ledger.set_mark_state(mark_id, outcome.state, outcome.detail)
        if outcome.state is MarkState.APPLIED and mark.undoes is not None:
            ledger.set_mark_state(mark.undoes, MarkState.UNDONE, None)
        tallies[outcome.state.value] += 1
        stopped = stopped or outcome.state is MarkState.FAILED
    return tallies


async def _mark(
    store: LinkHealStore, ledger: WindowContestLedger, run_id: str, mark: PlannedMark, mark_id: int,
) -> MarkOutcome:
    stale = await _corroborate(store, mark)
    if stale is not None:
        return stale
    ledger.set_mark_state(mark_id, MarkState.SENDING, None)
    reply = await store.write(
        mark.project_id,
        mark.child_id,
        mark.change,
        agent_id=link_heal_agent_id(run_id),
        causation_id=run_id,
        reason=journal_reason(run_id[:8], mark.action, mark.pre),
    )
    if not reply.landed:
        return MarkOutcome(MarkState.FAILED, f'{reply.error_type}: {reply.error}')
    return await _verify(store, mark)


async def _corroborate(store: LinkHealStore, mark: PlannedMark) -> MarkOutcome | None:
    """``None`` when the child still shows what *mark* was planned on, else why not."""
    try:
        record = await store.read(mark.project_id, mark.child_id)
    except StoreReadFailed as failure:
        return MarkOutcome(MarkState.FAILED, failure.error_type)
    stale = verification_mismatch(mark.pre, record)
    text_moved = record is not None and record.text_sha256 != mark.child_sha256
    if stale is None and mark.rests_on_text and text_moved:
        stale = StaleField.CHILD_SHA256
    return None if stale is None else MarkOutcome(MarkState.SKIPPED_STALE, stale.value)


async def _verify(store: LinkHealStore, mark: PlannedMark) -> MarkOutcome:
    """APPLIED when a re-read shows *mark*'s post-image, else a failure naming what differs."""
    try:
        record = await store.read(mark.project_id, mark.child_id)
    except StoreReadFailed as failure:
        return MarkOutcome(MarkState.FAILED, f'verify read: {failure.error_type}')
    mismatch = verification_mismatch(mark.post, record)
    if mismatch is not None:
        return MarkOutcome(MarkState.FAILED, f'verify: {mismatch.value}')
    return MarkOutcome(MarkState.APPLIED)


#: The author time of the write-triage flip commit (task 3169), earlier than its
#: 13:35Z hot reload, so the window errs toward examining more children.
WINDOW_SINCE = datetime(2026, 10, 11, 10, 52, 9, tzinfo=UTC)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2


def load_config(config_path: str | None) -> FusedMemoryConfig:
    """The config as its file reads now; ``$CONFIG_PATH`` when *config_path* is None."""
    with override_config_path(config_path):
        return FusedMemoryConfig()


def config_ledger_dir(config: FusedMemoryConfig) -> Path:
    """The directory link-heal's own ledger and run lock live in."""
    return Path(config.reconciliation.data_dir).resolve()


def home_project_root(config: FusedMemoryConfig) -> Path:
    """The fused-memory server's own project root, absolute."""
    taskmaster = config.taskmaster or TaskmasterConfig()
    return Path(taskmaster.project_root).expanduser().resolve()


@contextlib.asynccontextmanager
async def qdrant_census(config: FusedMemoryConfig) -> AsyncIterator[LinkCensus]:
    backend = Mem0Backend(config)
    try:
        yield QdrantLinkCensus(backend, config.mem0.collection_prefix)
    finally:
        await backend.close()


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class BackfillEnv:
    """What a run reaches beyond its arguments. The defaults are production's."""

    config_loader: Callable[[str | None], FusedMemoryConfig] = load_config
    tool_caller_for: Callable[[str], AbstractAsyncContextManager[ToolCaller]] = (
        server_tool_caller
    )
    census_for: Callable[[FusedMemoryConfig], AbstractAsyncContextManager[LinkCensus]] = (
        qdrant_census
    )
    ledger_dir_for: Callable[[FusedMemoryConfig], Path] = config_ledger_dir
    home_root_for: Callable[[FusedMemoryConfig], Path] = home_project_root
    now: Callable[[], datetime] = utc_now


REFUSALS = (Refused, StoreUnreachable, CensusFailed, RunLockHeld)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='mark_window_triage_contests.py',
        description='Mark the judge-written contests of the pre-marker window (task 6840).',
    )
    parser.add_argument('--config', help='fused-memory config YAML (default: $CONFIG_PATH)')
    parser.add_argument(
        '--server-url', help='fused-memory server (default: http://127.0.0.1:<server.port>)',
    )
    parser.add_argument(
        '--project', action='append', dest='projects', metavar='PROJECT',
        help='a project to survey (repeatable; default: link_heal.projects, else the home project)',
    )
    parser.add_argument(
        '--transcripts-root', action='append', dest='transcripts_roots', type=Path,
        metavar='DIR',
        help=(
            "a directory of Claude session transcripts (repeatable; default: the home "
            "project's dispatched-agent archive and ~/.claude/projects)"
        ),
    )
    parser.add_argument(
        '--since', metavar='ISO_DATETIME',
        help=f'children created from then, with a UTC offset (default: {WINDOW_SINCE.isoformat()})',
    )
    parser.add_argument(
        '--until', metavar='ISO_DATETIME',
        help='children created before then, with a UTC offset (default: now)',
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--apply', action='store_true', help='mark the judge-proven children (default: dry run)',
    )
    mode.add_argument(
        '--undo', metavar='RUN',
        help="take back an apply run's marks; RUN may be its first 8 characters",
    )
    return parser


@dataclass(frozen=True)
class Request:
    """A run's validated arguments."""

    projects: tuple[str, ...]
    transcripts_roots: tuple[Path, ...]
    window: CreatedWindow
    server_url: str


def _aware_time(value: str | None, flag: str, default: datetime) -> datetime:
    if value is None:
        return default
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise Refused(f'{flag} {value!r} is not an ISO datetime') from exc
    if parsed.tzinfo is None:
        raise Refused(f'{flag} {value!r} needs a UTC offset')
    return parsed


def _window(args: argparse.Namespace, now: datetime) -> CreatedWindow:
    since = _aware_time(args.since, '--since', WINDOW_SINCE)
    until = _aware_time(args.until, '--until', now)
    try:
        return CreatedWindow(since, until)
    except ValueError as exc:
        raise Refused(str(exc)) from exc


def _transcripts_roots(args: argparse.Namespace, home_root: Path) -> tuple[Path, ...]:
    roots = tuple(
        args.transcripts_roots
        or (agent_transcripts_dir(home_root), Path.home() / '.claude' / 'projects'),
    )
    missing = [str(root) for root in roots if not root.is_dir()]
    if missing:
        raise Refused(f'no transcripts directory at {", ".join(missing)}')
    return roots


def _server_url(args: argparse.Namespace, config: FusedMemoryConfig) -> str:
    return args.server_url or f'http://127.0.0.1:{config.server.port}'


def build_request(
    args: argparse.Namespace, config: FusedMemoryConfig, env: BackfillEnv,
) -> Request:
    home_root = env.home_root_for(config)
    projects = args.projects or config.link_heal.projects or [resolve_project_id(str(home_root))]
    return Request(
        projects=tuple(dict.fromkeys(projects)),
        transcripts_roots=_transcripts_roots(args, home_root),
        window=_window(args, env.now()),
        server_url=_server_url(args, config),
    )


@dataclass(frozen=True)
class Outcome:
    document: dict[str, Any]
    code: int


def _ack_totals(roots: Sequence[Path], transcripts: TranscriptScan) -> dict[str, Any]:
    every = [one for found in transcripts.acks.values() for one in found]
    return {
        'roots': [str(root) for root in roots],
        'acks': len(every),
        'memory_ids': len(transcripts.acks),
        'routed_contested': sum(
            1 for one in every if one.routed == OUTCOME_CONTESTED and not one.caller_declares_attach
        ),
        'unreadable': transcripts.unreadable,
    }


def survey_document(
    run_id: str,
    mode: RunMode,
    request: Request,
    transcripts: TranscriptScan,
    surveys: Sequence[ProjectSurvey],
) -> dict[str, Any]:
    return {
        'run_id': run_id,
        'mode': mode.value,
        'window': {
            'since': request.window.since.isoformat(),
            'until': request.window.until.isoformat(),
        },
        'transcripts': _ack_totals(request.transcripts_roots, transcripts),
        'projects': {one.project_id: one.document() for one in surveys},
    }


def _project_counts(surveys: Sequence[ProjectSurvey]) -> dict[str, dict[str, int]]:
    return {one.project_id: one.counts() for one in surveys}


def _survey_exit_code(surveys: Sequence[ProjectSurvey]) -> int:
    return EXIT_FAILED if any(one.read_failed for one in surveys) else EXIT_OK


async def _surveyed(
    request: Request, store: LinkHealStore, census: LinkCensus,
) -> tuple[TranscriptScan, tuple[ProjectSurvey, ...]]:
    for project_id in request.projects:
        await store.probe(project_id)
    transcripts = index_add_memory_acks(
        request.transcripts_roots, modified_since=request.window.since,
    )
    return transcripts, await survey(
        store, census, request.projects, request.window, transcripts.acks,
    )


async def _dry_run(
    request: Request, store: LinkHealStore, census: LinkCensus, ledger_dir: Path,
) -> Outcome:
    transcripts, surveys = await _surveyed(request, store, census)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger = WindowContestLedger(ledger_dir / LEDGER_FILENAME)
    try:
        run_id = ledger.start_run(RunMode.DRY_RUN, window=request.window)
        ledger.finish_run(run_id, projects=_project_counts(surveys))
    finally:
        ledger.close()
    document = survey_document(run_id, RunMode.DRY_RUN, request, transcripts, surveys)
    return Outcome(document, _survey_exit_code(surveys))


async def _apply(
    request: Request, store: LinkHealStore, census: LinkCensus, ledger_dir: Path,
) -> Outcome:
    transcripts, surveys = await _surveyed(request, store, census)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(ledger_dir / LOCK_FILENAME):
        ledger = WindowContestLedger(ledger_dir / LEDGER_FILENAME)
        try:
            run_id = ledger.start_run(RunMode.APPLY, window=request.window)
            candidates = [one for project in surveys for one in project.candidates]
            tallies = await apply_marks(store, ledger, run_id, candidates)
            ledger.finish_run(run_id, projects=_project_counts(surveys), marks=tallies)
        finally:
            ledger.close()
    document = {
        **survey_document(run_id, RunMode.APPLY, request, transcripts, surveys), 'marks': tallies,
    }
    failed = tallies[MarkState.FAILED.value] or tallies[MarkState.NOT_ATTEMPTED.value]
    return Outcome(document, EXIT_FAILED if failed else _survey_exit_code(surveys))


#: A reference to a run: its id or a prefix of it, as link-heal's own --undo
#: accepts one, so a typo cannot widen into another run.
RUN_REF = re.compile(r'[0-9a-f]{8,32}')


def _undo_target(ledger: WindowContestLedger, run_ref: str) -> str:
    """The apply run *run_ref* names, refused unless it may still have a mark in place."""
    if not RUN_REF.fullmatch(run_ref):
        raise Refused(f'{run_ref!r} is not a run reference: expected 8-32 hex characters')
    matches = ledger.runs_matching(run_ref)
    if not matches:
        raise Refused(f'no backfill run is named {run_ref!r}')
    if len(matches) > 1:
        raise Refused(f'{run_ref!r} names {len(matches)} runs; give more of the run id')
    ((run_id, mode),) = matches
    if mode is not RunMode.APPLY:
        raise Refused(f'run {run_id} is a {mode.value} run; only an apply run is undone')
    if not ledger.undoable_marks(run_id):
        raise Refused(f'run {run_id} has no mark applied or left sending')
    return run_id


async def _undo(run_ref: str, store: LinkHealStore, ledger_dir: Path) -> Outcome:
    ledger_path = ledger_dir / LEDGER_FILENAME
    if not ledger_path.exists():
        raise Refused(f'no backfill run is ledgered at {ledger_path}')
    with RunLock(ledger_dir / LOCK_FILENAME):
        ledger = WindowContestLedger(ledger_path)
        try:
            apply_run = _undo_target(ledger, run_ref)
            for project_id in dict.fromkeys(row.project_id for row in ledger.undoable_marks(apply_run)):
                await store.probe(project_id)
            run_id = ledger.start_run(RunMode.UNDO, undo_of=apply_run)
            tallies = await undo_marks(store, ledger, run_id, apply_run)
            ledger.finish_run(run_id, marks=tallies)
        finally:
            ledger.close()
    document = {'run_id': run_id, 'mode': RunMode.UNDO.value, 'undo_of': apply_run, 'marks': tallies}
    failed = tallies[MarkState.FAILED.value] or tallies[MarkState.NOT_ATTEMPTED.value]
    return Outcome(document, EXIT_FAILED if failed else EXIT_OK)


async def _run_command(
    args: argparse.Namespace, config: FusedMemoryConfig, env: BackfillEnv,
) -> Outcome:
    if args.undo is not None:
        async with env.tool_caller_for(_server_url(args, config)) as tool_caller:
            return await _undo(args.undo, LinkHealStore(tool_caller), env.ledger_dir_for(config))
    request = build_request(args, config, env)
    command = _apply if args.apply else _dry_run
    async with (
        env.tool_caller_for(request.server_url) as tool_caller,
        env.census_for(config) as census,
    ):
        return await command(request, LinkHealStore(tool_caller), census, env.ledger_dir_for(config))


async def run(argv: Sequence[str], env: BackfillEnv) -> int:
    args = build_parser().parse_args(argv)
    config = env.config_loader(args.config)
    try:
        outcome = await _run_command(args, config, env)
    except REFUSALS as refusal:
        print(f'mark_window_triage_contests refused: {refusal}', file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(outcome.document, indent=2, sort_keys=True))
    return outcome.code


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    return asyncio.run(run(sys.argv[1:], BackfillEnv()))


if __name__ == '__main__':
    sys.exit(main())
