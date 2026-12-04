#!/usr/bin/env python3
"""Re-map open tasks' declared files after landings on main moved code out of them.

For each first-parent landing, oldest first, the open tasks declaring a file
the landing moved top-level definitions out of get ``metadata.files``
rewritten, as their own ``path::symbol`` citations decide
(scripts/declared_files_remap.py). Running and lock-holding tasks are skipped.

    --range BASE..HEAD   a manual or retroactive run over that range
    --follow             the timer's run: from the ledger's follow cursor to main

Every outcome is appended to ``data/orchestrator/declared_files_remap.jsonl``;
``--dry-run`` writes nothing and prints what it would record. Exit 0 when
every landing was processed, 2 when a tool call failed, or a task was left
because lock state was unknown or its write failed: that landing stays
unprocessed for the next run. Usage: ``docs/task-authoring.md`` §9; the timer:
``OPERATIONS.md`` §12.

    uv run --no-sync --project shared python scripts/remap_declared_files_after_move.py --range BASE..HEAD
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

try:
    from dashboard.config import DEFAULT_FUSED_MEMORY_URLS
    from shared.mcp_post import mcp_server_base
    from shared.mcp_session import McpCallError, SyncMcpSession
    from shared.project_layout import (
        default_project_root,
        orchestrator_data_dir,
        scheduler_state_json,
    )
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

from declared_files_remap import (
    RemapDecision,
    RemapOutcome,
    SymbolsOf,
    decide_remap,
    declared_files,
)
from moved_symbols import LandingMoves, MovedSymbol, landing_moves, symbols_at
from scrubbed_git import git_output

AGENT_ID = 'declared-files-remap'
LEDGER_NAME = 'declared_files_remap.jsonl'
MAIN_BRANCH = 'main'
SCRIPT_PATH = f'scripts/{Path(__file__).name}'
FUSED_MEMORY_URL_ENV = 'FUSED_MEMORY_MCP_URL'
FUSED_MEMORY_TIMEOUT_SECS = 120
_TEXT_FIELDS = ('title', 'description', 'details')
_DECLARER_FIELDS = ('status', 'metadata.files', *_TEXT_FIELDS)

DELIBERATE_REFUSALS = frozenset({'LockCharterViolation'})
"""update_task ``error_type``s that refuse this write on purpose, so a retry
would be refused again: fused_memory/middleware/lock_charter_guard.py::lock_charter_error,
for a task whose files already hold a directory entry."""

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
    WRITE_FAILED = 'write_failed'
    LOCK_STATE_UNKNOWN = 'lock_state_unknown'


RETRIED_REASONS = frozenset({SkipReason.LOCK_STATE_UNKNOWN, SkipReason.WRITE_FAILED})
"""Skips that leave their landing unprocessed, so the next run decides the task again."""


class RecordKind(StrEnum):
    REMAPPED = 'remapped'
    SKIPPED = 'skipped'
    LANDING_PROCESSED = 'landing_processed'
    CURSOR_INITIALIZED = 'cursor_initialized'


_CURSOR_KINDS = frozenset({RecordKind.LANDING_PROCESSED, RecordKind.CURSOR_INITIALIZED})


def _moved_json(moves: Iterable[MovedSymbol]) -> list[dict[str, str]]:
    return [
        {'old_path': moved.old_path, 'symbol': moved.symbol, 'new_path': moved.new_path}
        for moved in moves
    ]


def _header(kind: RecordKind, landing: str, mode: RunMode, at: datetime) -> dict[str, object]:
    return {'kind': str(kind), 'landing': landing, 'mode': str(mode), 'at': at.isoformat()}


@dataclass(frozen=True)
class Remapped:
    """*task_id*'s declared files were rewritten for *landing*."""

    kind: ClassVar[RecordKind] = RecordKind.REMAPPED
    landing: str
    mode: RunMode
    task_id: str
    decision: RemapDecision
    at: datetime

    def to_json(self) -> dict[str, object]:
        return _header(self.kind, self.landing, self.mode, self.at) | {
            'task_id': self.task_id, 'outcome': str(self.decision.outcome),
            'old_files': list(self.decision.old_files), 'new_files': list(self.decision.new_files),
            'moved': _moved_json(self.decision.justification),
        }


@dataclass(frozen=True)
class Skipped:
    """*task_id*'s declared files would change for *landing*, but were left for *reason*."""

    kind: ClassVar[RecordKind] = RecordKind.SKIPPED
    landing: str
    mode: RunMode
    task_id: str
    decision: RemapDecision
    reason: SkipReason
    at: datetime
    error: str | None = None
    error_type: str | None = None

    def to_json(self) -> dict[str, object]:
        record = _header(self.kind, self.landing, self.mode, self.at) | {
            'task_id': self.task_id, 'reason': str(self.reason),
            'old_files': list(self.decision.old_files), 'new_files': list(self.decision.new_files),
            'moved': _moved_json(self.decision.justification),
        }
        refusal = {'error': self.error, 'error_type': self.error_type}
        return record | {key: value for key, value in refusal.items() if value is not None}


@dataclass(frozen=True)
class LandingProcessed:
    """Every open declarer of *landing*'s moved-from paths was decided."""

    kind: ClassVar[RecordKind] = RecordKind.LANDING_PROCESSED
    landing: str
    mode: RunMode
    moves: LandingMoves
    at: datetime

    def to_json(self) -> dict[str, object]:
        return _header(self.kind, self.landing, self.mode, self.at) | {
            'moved': _moved_json(self.moves.symbols), 'renames': dict(self.moves.renames),
        }


@dataclass(frozen=True)
class CursorInitialized:
    """The first follow run found no cursor: it starts after *landing*, main's head then."""

    kind: ClassVar[RecordKind] = RecordKind.CURSOR_INITIALIZED
    landing: str
    at: datetime

    def to_json(self) -> dict[str, object]:
        return _header(self.kind, self.landing, RunMode.FOLLOW, self.at)


Record = Remapped | Skipped | LandingProcessed | CursorInitialized


@dataclass(frozen=True)
class RunReport:
    """Every record a run wrote (or in a dry run would have), and whether it processed every landing."""

    records: tuple[Record, ...]
    complete: bool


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

    A landing where a task was skipped for a RETRIED_REASONS reason is left
    unprocessed and ends the run, so a follow cursor never passes it. A tool
    transport failure propagates, as does ToolReplyError for a read that
    answered an error.
    """
    project_root = str(root)
    ledger = _Ledger(project_root, dry_run=dry_run)
    for landing in landings:
        moves = landing_moves(project_root, landing)
        if not _remap_landing(_Landing(project_root, moves, mode, dry_run), tool_call, ledger):
            return RunReport(tuple(ledger.records), complete=False)
    return RunReport(tuple(ledger.records), complete=True)


@dataclass(frozen=True)
class _Landing:
    root: str
    moves: LandingMoves
    mode: RunMode
    dry_run: bool


def _remap_landing(landing: _Landing, tool_call: ToolCall, ledger: _Ledger) -> bool:
    """Record *landing*'s outcomes; whether it was fully processed, which it is
    unless a task was skipped for a RETRIED_REASONS reason."""
    processed = _remap_declarers(landing, tool_call, ledger) if landing.moves.sources else True
    if processed:
        ledger.record(LandingProcessed(landing.moves.landing, landing.mode, landing.moves, _now()))
    return processed


def _remap_declarers(landing: _Landing, tool_call: ToolCall, ledger: _Ledger) -> bool:
    """Decide each open declarer from the one listing, then re-read only a task
    whose files would change, deciding again on that fresh read before writing."""
    moves = landing.moves
    lock_state = _read_lock_state(landing.root)
    symbols_of: SymbolsOf = functools.cache(functools.partial(symbols_at, landing.root, moves.parent))
    every_task_settled = True
    for listed in _open_declarers(landing.root, tool_call, moves.sources):
        if _decide(listed, moves, symbols_of).outcome is RemapOutcome.UNCHANGED:
            continue
        task_id = str(listed['id'])
        task = _get_task(landing.root, tool_call, task_id)
        decision = _decide(task, moves, symbols_of)
        if decision.outcome is RemapOutcome.UNCHANGED:
            continue
        outcome = _apply(landing, tool_call, task_id, task, decision, lock_state)
        ledger.record(outcome)
        if isinstance(outcome, Skipped) and outcome.reason in RETRIED_REASONS:
            every_task_settled = False
    return every_task_settled


def _decide(task: Mapping[str, object], moves: LandingMoves, symbols_of: SymbolsOf) -> RemapDecision:
    text = '\n'.join(str(task.get(field) or '') for field in _TEXT_FIELDS)
    return decide_remap(declared_files(task.get('metadata')), text, moves, symbols_of)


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
            error_type = reply.get('error_type')
            refused = error_type in DELIBERATE_REFUSALS
            return Skipped(
                sha, mode, task_id, decision,
                SkipReason.WRITE_REFUSED if refused else SkipReason.WRITE_FAILED, _now(),
                error=str(reply['error']), error_type=None if error_type is None else str(error_type),
            )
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


def _open_declarers(root: str, tool_call: ToolCall, sources: frozenset[str]) -> list[Mapping[str, object]]:
    """The open tasks declaring any of *sources*, each projected to its id, status, files and text."""
    reply = _read(tool_call, 'get_tasks', {
        'project_root': root,
        'statuses': sorted(str(status) for status in ACTIVE),
        'fields': list(_DECLARER_FIELDS),
    })
    tasks = reply.get('tasks')
    if not isinstance(tasks, list):
        raise ToolReplyError(f'get_tasks answered no task list: {reply!r}')
    return [
        task for task in tasks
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


# ── Which landings a run covers ──


def range_landings(root: str, rev_range: str) -> tuple[str, ...]:
    """The first-parent commits of *rev_range* (``BASE..HEAD``), oldest first."""
    return tuple(git_output(root, 'rev-list', '--first-parent', '--reverse', rev_range).split())


def follow_cursor(root: str) -> str | None:
    """Where a follow run starts: the ledger's newest follow record, else the
    first-parent commit on main that added this script; None when neither exists."""
    from_ledger = _ledger_follow_cursor(root)
    if from_ledger is not None:
        return from_ledger
    script_landed = git_output(
        root, 'log', '--first-parent', '--diff-filter=A', '--format=%H', '-1', MAIN_BRANCH, '--', SCRIPT_PATH,
    ).strip()
    return script_landed or None


def _ledger_follow_cursor(root: str) -> str | None:
    try:
        lines = ledger_path(root).read_text(encoding='utf-8').splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        record = _parsed(line)
        landing = record.get('landing')
        if record.get('mode') == RunMode.FOLLOW and record.get('kind') in _CURSOR_KINDS and isinstance(landing, str):
            return landing
    return None


def _parsed(line: str) -> dict[str, object]:
    """One ledger line's record; {} for a line a crash tore."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return {}
    return record if isinstance(record, dict) else {}


# ── The command line ──


class _LazySession:
    """A ToolCall over one SyncMcpSession, opened at the first call and closed with *stack*."""

    def __init__(self, url: str, stack: contextlib.ExitStack) -> None:
        self._url = url
        self._stack = stack
        self._session: SyncMcpSession | None = None

    def __call__(self, tool: str, arguments: dict[str, object]) -> Mapping[str, object]:
        if self._session is None:
            self._session = self._stack.enter_context(SyncMcpSession(
                mcp_server_base(self._url), client_name=AGENT_ID, timeout=FUSED_MEMORY_TIMEOUT_SECS,
            ))
        return self._session.call_tool(tool, arguments)


def _rev_range(value: str) -> str:
    if '..' not in value or value.startswith('-'):
        raise argparse.ArgumentTypeError(f'{value!r} is not a BASE..HEAD range')
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='remap_declared_files_after_move.py',
        description="Re-map open tasks' metadata.files after landings moved code out of a declared file.",
        epilog=(
            'Exit 0: every landing processed. Exit 2: a tool call failed, or a task was left '
            'because lock state was unknown or its write failed.'
        ),
    )
    parser.add_argument('--project-root', type=Path, default=None, help="the main checkout (default: this checkout's)")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--range', type=_rev_range, help='process the first-parent landings of BASE..HEAD')
    which.add_argument('--follow', action='store_true', help="process main's landings after the ledger cursor")
    parser.add_argument('--dry-run', action='store_true', help='write no task and no ledger; print the would-be records')
    parser.add_argument(
        '--fused-memory-url', default=None,
        help=f'fused-memory base URL (default: ${FUSED_MEMORY_URL_ENV} or {DEFAULT_FUSED_MEMORY_URLS[0]})',
    )
    return parser


def _run(args: argparse.Namespace, root: str, tool_call: ToolCall) -> RunReport:
    if args.range is not None:
        return remap_landings(root, range_landings(root, args.range), tool_call, mode=RunMode.RANGE, dry_run=args.dry_run)
    cursor = follow_cursor(root)
    if cursor is None:
        initialized = CursorInitialized(git_output(root, 'rev-parse', '--verify', MAIN_BRANCH).strip(), _now())
        if not args.dry_run:
            _append(ledger_path(root), initialized)
        return RunReport((initialized,), complete=True)
    landings = range_landings(root, f'{cursor}..{MAIN_BRANCH}')
    return remap_landings(root, landings, tool_call, mode=RunMode.FOLLOW, dry_run=args.dry_run)


def _print_report(report: RunReport, *, dry_run: bool) -> None:
    """The records themselves in a dry run (and a cursor initialisation always), then one summary per landing."""
    kinds_by_landing: dict[str, list[RecordKind]] = {}
    for record in report.records:
        if dry_run or isinstance(record, CursorInitialized):
            print(json.dumps(record.to_json(), sort_keys=True))
        if not isinstance(record, CursorInitialized):
            kinds_by_landing.setdefault(record.landing, []).append(record.kind)
    for landing, kinds in kinds_by_landing.items():
        print(json.dumps({
            'kind': 'landing_summary', 'landing': landing, 'dry_run': dry_run,
            'remapped': kinds.count(RecordKind.REMAPPED), 'skipped': kinds.count(RecordKind.SKIPPED),
            'processed': RecordKind.LANDING_PROCESSED in kinds,
        }, sort_keys=True))


def main(argv: list[str] | None = None, *, tool_call: ToolCall | None = None) -> int:
    args = _parser().parse_args(argv)
    root = str(args.project_root or default_project_root())
    url = args.fused_memory_url or os.environ.get(FUSED_MEMORY_URL_ENV, DEFAULT_FUSED_MEMORY_URLS[0])
    try:
        with contextlib.ExitStack() as stack:
            report = _run(args, root, tool_call or _LazySession(url, stack))
    except (McpCallError, ToolReplyError, subprocess.SubprocessError, OSError) as exc:
        print(f'remap_declared_files_after_move.py: run failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    _print_report(report, dry_run=args.dry_run)
    if not report.complete:
        held = sorted({
            str(record.reason) for record in report.records
            if isinstance(record, Skipped) and record.reason in RETRIED_REASONS
        })
        print(f'remap_declared_files_after_move.py: a task was left ({", ".join(held)}), '
              'so its landing stays unprocessed for the next run', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
