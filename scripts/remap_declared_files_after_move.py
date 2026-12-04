#!/usr/bin/env python3
"""Re-map open tasks' declared files after landings on main moved code out of them."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

try:
    from shared.project_layout import orchestrator_data_dir, scheduler_state_json
    from shared.scheduler_state import MalformedSnapshotError, SchedulerStateSnapshot
    from shared.task_claimant import DEFAULT_CLAIMANT_HEARTBEAT_TTL, has_live_claimant
    from shared.task_statuses import ACTIVE, TaskStatus
except ImportError as exc:
    print(
        f'remap_declared_files_after_move.py: {exc} -- run it as '
        '`uv run --no-sync --project shared python scripts/remap_declared_files_after_move.py`',
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

from declared_files_remap import RemapDecision, RemapOutcome, decide_remap, declared_files
from moved_symbols import LandingMoves, MovedSymbol, landing_moves, symbols_at

AGENT_ID = 'declared-files-remap'
LEDGER_NAME = 'declared_files_remap.jsonl'
_TEXT_FIELDS = ('title', 'description', 'details')

ToolCall = Callable[[str, dict[str, object]], Mapping[str, object]]
"""One MCP tool call: tool name and arguments in, the tool's reply out."""


class ToolReplyError(Exception):
    """A read the run depends on answered an error or an unexpected shape."""


class RunMode(StrEnum):
    FOLLOW = 'follow'
    RANGE = 'range'


class SkipReason(StrEnum):
    RUNNING = 'running'
    HOLDS_LOCKS = 'holds_locks'
    WRITE_REFUSED = 'write_refused'
    LOCK_STATE_UNKNOWN = 'lock_state_unknown'


def _moved_json(moves: Iterable[MovedSymbol]) -> list[dict[str, str]]:
    return [
        {'old_path': moved.old_path, 'symbol': moved.symbol, 'new_path': moved.new_path}
        for moved in moves
    ]


@dataclass(frozen=True)
class Remapped:
    """*task_id*'s declared files were rewritten for *landing*."""

    landing: str
    mode: RunMode
    task_id: str
    decision: RemapDecision
    at: datetime

    def to_json(self) -> dict[str, object]:
        return {
            'kind': 'remapped', 'landing': self.landing, 'mode': str(self.mode),
            'task_id': self.task_id, 'outcome': str(self.decision.outcome),
            'old_files': list(self.decision.old_files), 'new_files': list(self.decision.new_files),
            'moved': _moved_json(self.decision.justification), 'at': self.at.isoformat(),
        }


@dataclass(frozen=True)
class Skipped:
    """*task_id*'s declared files would change for *landing*, but were left for *reason*."""

    landing: str
    mode: RunMode
    task_id: str
    decision: RemapDecision
    reason: SkipReason
    at: datetime
    detail: str | None = None

    def to_json(self) -> dict[str, object]:
        record: dict[str, object] = {
            'kind': 'skipped', 'landing': self.landing, 'mode': str(self.mode),
            'task_id': self.task_id, 'reason': str(self.reason),
            'old_files': list(self.decision.old_files), 'new_files': list(self.decision.new_files),
            'moved': _moved_json(self.decision.justification), 'at': self.at.isoformat(),
        }
        if self.detail is not None:
            record['detail'] = self.detail
        return record


@dataclass(frozen=True)
class LandingProcessed:
    """Every open declarer of *landing*'s moved-from paths was decided."""

    landing: str
    mode: RunMode
    moves: LandingMoves
    at: datetime

    def to_json(self) -> dict[str, object]:
        return {
            'kind': 'landing_processed', 'landing': self.landing, 'mode': str(self.mode),
            'moved': _moved_json(self.moves.symbols), 'renames': dict(self.moves.renames),
            'at': self.at.isoformat(),
        }


Record = Remapped | Skipped | LandingProcessed


@dataclass(frozen=True)
class RunReport:
    """Every record a run wrote, or in a dry run would have written."""

    records: tuple[Record, ...]


def ledger_path(root: str | os.PathLike[str]) -> Path:
    return orchestrator_data_dir(root) / LEDGER_NAME


def _append(path: Path, record: Record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as ledger:
        ledger.write(json.dumps(record.to_json(), sort_keys=True) + '\n')
        ledger.flush()
        os.fsync(ledger.fileno())


class _Ledger:
    """Collects one run's records, appending each to the ledger file unless the run is dry."""

    def __init__(self, root: str, *, dry_run: bool) -> None:
        self._path = None if dry_run else ledger_path(root)
        self.records: list[Record] = []

    def record(self, record: Record) -> None:
        self.records.append(record)
        if self._path is not None:
            _append(self._path, record)


def remap_landings(
    root: str | os.PathLike[str],
    landings: Iterable[str],
    tool_call: ToolCall,
    *,
    mode: RunMode,
    dry_run: bool = False,
) -> RunReport:
    """Decide and write the declared files of every open declarer of each landing's moves, oldest first.

    A tool transport failure propagates, as does ToolReplyError for a read
    that answered an error.
    """
    project_root = str(root)
    ledger = _Ledger(project_root, dry_run=dry_run)
    for landing in landings:
        _remap_landing(_Landing(project_root, landing_moves(project_root, landing), mode, dry_run), tool_call, ledger)
    return RunReport(tuple(ledger.records))


@dataclass(frozen=True)
class _Landing:
    root: str
    moves: LandingMoves
    mode: RunMode
    dry_run: bool


def _remap_landing(landing: _Landing, tool_call: ToolCall, ledger: _Ledger) -> None:
    moves = landing.moves
    if moves.sources:
        lock_state = _read_lock_state(landing.root)
        symbols_of = functools.cache(functools.partial(symbols_at, landing.root, moves.parent))
        for task_id in _open_declarers(landing.root, tool_call, moves.sources):
            task = _get_task(landing.root, tool_call, task_id)
            text = '\n'.join(str(task.get(field) or '') for field in _TEXT_FIELDS)
            decision = decide_remap(declared_files(task.get('metadata')), text, moves, symbols_of)
            if decision.outcome is not RemapOutcome.UNCHANGED:
                ledger.record(_apply(landing, tool_call, task_id, task, decision, lock_state))
    ledger.record(LandingProcessed(moves.landing, landing.mode, moves, _now()))


def _apply(
    landing: _Landing,
    tool_call: ToolCall,
    task_id: str,
    task: Mapping[str, object],
    decision: RemapDecision,
    lock_state: SchedulerStateSnapshot | None,
) -> Remapped | Skipped:
    sha, mode = landing.moves.landing, landing.mode
    reason = _skip_reason(task_id, task, lock_state)
    if reason is not None:
        return Skipped(sha, mode, task_id, decision, reason, _now())
    if not landing.dry_run:
        reply = tool_call('update_task', _update_arguments(landing.root, sha, task_id, decision))
        if 'error' in reply:
            return Skipped(sha, mode, task_id, decision, SkipReason.WRITE_REFUSED, _now(), str(reply['error']))
    return Remapped(sha, mode, task_id, decision, _now())


def _skip_reason(
    task_id: str, task: Mapping[str, object], lock_state: SchedulerStateSnapshot | None,
) -> SkipReason | None:
    if task.get('status') == TaskStatus.IN_PROGRESS or has_live_claimant(
        task, _now(), DEFAULT_CLAIMANT_HEARTBEAT_TTL,
    ):
        return SkipReason.RUNNING
    if lock_state is None:
        return SkipReason.LOCK_STATE_UNKNOWN
    if task_id in lock_state.holder_task_ids():
        return SkipReason.HOLDS_LOCKS
    return None


def _update_arguments(root: str, landing: str, task_id: str, decision: RemapDecision) -> dict[str, object]:
    files_digest = hashlib.sha256('\0'.join(decision.new_files).encode('utf-8')).hexdigest()[:12]
    return {
        'id': task_id,
        'project_root': root,
        'metadata': {'files': list(decision.new_files)},
        'metadata_mode': 'merge',
        'agent_id': AGENT_ID,
        'client_op_id': f'{AGENT_ID}:{landing}:{task_id}:{files_digest}',
    }


def _read_lock_state(root: str) -> SchedulerStateSnapshot | None:
    try:
        return SchedulerStateSnapshot.from_bytes(scheduler_state_json(root).read_bytes())
    except (OSError, MalformedSnapshotError):
        return None


def _open_declarers(root: str, tool_call: ToolCall, sources: frozenset[str]) -> list[str]:
    reply = _read(tool_call, 'get_tasks', {
        'project_root': root,
        'statuses': sorted(str(status) for status in ACTIVE),
        'fields': ['status', 'metadata.files'],
    })
    tasks = reply.get('tasks')
    if not isinstance(tasks, list):
        raise ToolReplyError(f'get_tasks answered no task list: {reply!r}')
    return [
        str(task['id']) for task in tasks
        if isinstance(task, Mapping) and sources.intersection(declared_files(task.get('metadata')))
    ]


def _get_task(root: str, tool_call: ToolCall, task_id: str) -> Mapping[str, object]:
    return _read(tool_call, 'get_task', {'id': task_id, 'project_root': root})


def _read(tool_call: ToolCall, tool: str, arguments: dict[str, object]) -> Mapping[str, object]:
    reply = tool_call(tool, arguments)
    if not isinstance(reply, Mapping) or 'error' in reply:
        raise ToolReplyError(f'{tool} answered {reply!r}')
    return reply


def _now() -> datetime:
    return datetime.now(UTC)
