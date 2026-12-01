"""The cadenced PTODO liveness sweep: the only automated consumer of reify-audit's task-DB lanes.

Every interval it runs ``reify-audit --pattern PTODO --require-tasks-db``
against the project's main checkout, the one that holds the task DB, and files
ONE deduplicated healing task for the findings no open task already carries.
It never edits the tree, and never cancels, blocks or halts anything. Why the
lanes need a consumer: ``/home/leo/src/reify/docs/prds/reify-audit-ptodo-detector.md``
§19. Operating it: ``OPERATIONS.md`` §"The PTODO liveness sweep (reify)".
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Protocol

from escalation.queue import EscalationQueue
from shared.elision import elide_at_word
from shared.proc_group import spawn_group_leader, terminate_process_group
from shared.task_statuses import ACTIVE, TaskStatus
from shared.task_submit import SubmitOutcome, SubmittedTask

logger = logging.getLogger(__name__)

# The ratchet-owned kinds: reify crates/reify-audit/src/ptodo.rs::Kind.  Every
# other PTodo kind depends on the task DB and is this sweep's to heal.
STRUCTURAL_KINDS: frozenset[str] = frozenset({'untracked', 'malformed-cite', 'phantom-tracking', 'bare-ignore'})

FINGERPRINTS_KEY = 'ptodo_fingerprints'
SPAWN_CONTEXT = 'ptodo_liveness_sweep'
AUDIT_TIMEOUT_SECS = 1800.0

# reify-audit's exit code when --require-tasks-db cannot use the task DB.
TASKS_DB_REFUSED_EXIT = 255

_PTODO_PATTERN = 'PTodo'
_TITLE_CAP = 100
_ASCII_WHITESPACE = frozenset(' \t\n\x0c\r')


def _fold_whitespace(text: str) -> str:
    folded: list[str] = []
    in_whitespace = True
    for char in text:
        if char in _ASCII_WHITESPACE:
            if not in_whitespace:
                folded.append(' ')
                in_whitespace = True
        else:
            folded.append(char)
            in_whitespace = False
    return ''.join(folded).removesuffix(' ')


def fingerprint(path: str, summary: str) -> str:
    """A copy of reify crates/reify-audit/src/ptodo.rs::fingerprint, the rule's home."""
    kind, separator, after_kind = summary.partition(':')
    if not separator:
        return f'{path} :: {summary} :: '
    after_kind = after_kind.removeprefix(' ')
    if after_kind.startswith('line '):
        rest = after_kind.removeprefix('line ')
        digits = len(rest) - len(rest.lstrip('0123456789'))
        after_kind = rest[digits:].removeprefix(': ')
    return f'{path} :: {kind.strip()} :: {_fold_whitespace(after_kind)}'


@dataclass(frozen=True)
class PtodoFinding:
    """One task-DB-dependent PTodo finding; ``path`` is reify's ``task_id`` (a file, or a task id)."""

    path: str
    severity: str
    summary: str
    located_in_tree: bool

    @property
    def kind(self) -> str:
        return self.summary.partition(':')[0].strip()

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.path, self.summary)


def _first_json_array(stderr: str) -> list | None:
    decoder = json.JSONDecoder()
    offset = 0
    for line in stderr.splitlines(keepends=True):
        if line.startswith('['):
            try:
                value, _ = decoder.raw_decode(stderr, offset)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, list):
                return value
        offset += len(line)
    return None


def _is_located_in_tree(entry: dict) -> bool:
    return any(
        isinstance(evidence, dict) and evidence.get('File', {}).get('path') == entry['task_id']
        for evidence in entry.get('evidence', ())
    )


def _db_dependent(entries: list) -> tuple[PtodoFinding, ...]:
    findings = (
        PtodoFinding(
            path=entry['task_id'],
            severity=entry['severity'],
            summary=entry['summary'],
            located_in_tree=_is_located_in_tree(entry),
        )
        for entry in entries
        if entry.get('pattern') == _PTODO_PATTERN
    )
    return tuple(finding for finding in findings if finding.kind not in STRUCTURAL_KINDS)


def parse_audit_findings(stderr: str) -> tuple[PtodoFinding, ...] | None:
    """The DB-dependent PTodo findings on reify-audit's stderr, or None when it carries no findings array."""
    entries = _first_json_array(stderr)
    return None if entries is None else _db_dependent(entries)


class HealingTaskStore(Protocol):
    """The task-store port the sweep files through; ``chronic_flake.py::SchedulerChronicFlakeTaskClient`` fits it."""

    async def submit_task(self, arguments: dict) -> SubmitOutcome: ...

    async def find_tasks_by_metadata(
        self, key: str, value: str | None, statuses: Sequence[str], *, include_value: bool = False,
    ) -> tuple[list[dict], Exception | None]: ...

    async def commit_planning(self, task_ids: list[str]) -> None: ...


@dataclass(frozen=True)
class PassReport:
    """What one pass saw and did; ``new_findings`` is None when the open healing tasks could not be read."""

    exit_code: int | None
    total_findings: int = 0
    db_dependent_findings: int = 0
    new_findings: int | None = 0
    filed_task_id: str | None = None


@dataclass(frozen=True)
class _Exited:
    exit_code: int | None
    stderr: str


@dataclass(frozen=True)
class Completed:
    exit_code: int
    total_findings: int
    findings: tuple[PtodoFinding, ...]


@dataclass(frozen=True)
class TasksDbRefused:
    stderr: str


@dataclass(frozen=True)
class AuditFailed:
    exit_code: int | None
    reason: str
    stderr: str


AuditOutcome = Completed | TasksDbRefused | AuditFailed


async def _terminate_group(proc: asyncio.subprocess.Process) -> None:
    await terminate_process_group(proc, proc.pid)


async def _run_bounded(argv: Sequence[str], *, cwd: Path, timeout_secs: float) -> _Exited:
    """*argv*'s exit code and stderr; exit code None once it outlives *timeout_secs*.

    The child leads its own session, so however this returns, a cancel included, its whole group goes with it.
    """
    proc = await spawn_group_leader(
        *argv, kill_group=_terminate_group, cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_secs)
    except TimeoutError:
        return _Exited(exit_code=None, stderr='')
    finally:
        if proc.returncode is None:
            await _terminate_group(proc)
    return _Exited(exit_code=proc.returncode, stderr=stderr.decode('utf-8', errors='replace'))


def _audit_argv(binary: Path, project_root: Path) -> list[str]:
    return ['nice', '-n', '5', str(binary), '--project-root', str(project_root), '--pattern', 'PTODO',
            '--require-tasks-db']


def _classify(exited: _Exited) -> AuditOutcome:
    if exited.exit_code is None:
        return AuditFailed(exit_code=None, reason='timed out', stderr=exited.stderr)
    if exited.exit_code == TASKS_DB_REFUSED_EXIT:
        return TasksDbRefused(stderr=exited.stderr)
    entries = _first_json_array(exited.stderr)
    if entries is None:
        return AuditFailed(exit_code=exited.exit_code, reason=f'exit {exited.exit_code}', stderr=exited.stderr)
    return Completed(exit_code=exited.exit_code, total_findings=len(entries), findings=_db_dependent(entries))


async def _audit(project_root: Path, timeout_secs: float) -> AuditOutcome:
    binary = project_root / 'target' / 'release' / 'reify-audit'
    return _classify(await _run_bounded(_audit_argv(binary, project_root), cwd=project_root, timeout_secs=timeout_secs))


async def _carried_fingerprints(task_client: HealingTaskStore) -> set[str] | None:
    """Every fingerprint an open healing task carries, releasing any carrier a failed filing left deferred."""
    rows, error = await task_client.find_tasks_by_metadata(
        FINGERPRINTS_KEY, None, sorted(ACTIVE), include_value=True,
    )
    if error is not None:
        logger.warning(
            'ptodo-liveness-sweep: could not read the open healing tasks (%s); filing nothing this run', error,
        )
        return None
    deferred = [str(row['task_id']) for row in rows if row.get('status') == TaskStatus.DEFERRED]
    if deferred:
        await task_client.commit_planning(deferred)
    return {
        held
        for row in rows
        if isinstance(row.get('matched_value'), list)
        for held in row['matched_value']
        if isinstance(held, str)
    }


_RUBRIC = """\
## How to heal each finding

- `orphaned`, `g-allow-orphaned`: the cited task is closed. Delete the marker when its work is done, \
rewrite it as history (no marker) when it records a decision, or re-cite a LIVE task that still owns the work.
- `unknown-id`, `g-allow-unknown-id`: the cited id is no task. Re-cite a LIVE owner. A small-id false \
positive (a number that is not a task cite) is reworded; never widen the cite grammar to admit it.
- `parked-on-anchor`: the cited task is a do-not-complete anchor. Re-cite the LIVE task that owns the work.
- `task-cites-deleted-path`, `task-cites-renamed-path`: fix the citing task's metadata.files (drop the \
deleted path, or point it at the rename target).
- Never append a finding to the ptodo baseline: the baseline is the structural ratchet's, and none of these \
kinds is structural.

Why these lanes have a healing sweep: docs/prds/reify-audit-ptodo-detector.md §19."""


def _heading(finding: PtodoFinding) -> str:
    return f'### `{finding.path}`' if finding.located_in_tree else f'### task #{finding.path} (metadata.files)'


def _healing_task_arguments(findings: Sequence[PtodoFinding], project_root: Path) -> dict:
    ordered = sorted(findings, key=lambda finding: (not finding.located_in_tree, finding.path))
    locations = list(dict.fromkeys(_heading(finding).removeprefix('### ') for finding in ordered))
    sections = [
        '\n'.join([heading, *(f'- [{finding.severity}] {finding.summary}' for finding in group)])
        for heading, group in groupby(ordered, key=_heading)
    ]
    count = len(ordered)
    description = '\n\n'.join([
        f'The PTODO liveness sweep (`reify-audit --pattern PTODO --require-tasks-db` on the main checkout) '
        f'found {count} task-DB-dependent finding{"s" if count != 1 else ""} that no open healing task carries.',
        _RUBRIC,
        '## Findings',
        *sections,
    ])
    return {
        'title': elide_at_word(
            f'Heal {count} PTODO liveness finding{"s" if count != 1 else ""}: {", ".join(locations)}', _TITLE_CAP,
        ),
        'description': description,
        'priority': 'medium' if any(finding.severity == 'High' for finding in ordered) else 'low',
        'project_root': str(project_root),
        'metadata': {
            'spawn_context': SPAWN_CONTEXT,
            FINGERPRINTS_KEY: sorted({finding.fingerprint for finding in ordered}),
            'files': sorted({finding.path for finding in ordered if finding.located_in_tree}),
        },
    }


async def _file(task_client: HealingTaskStore, arguments: dict) -> str | None:
    """File *arguments* in planning mode and release it; the curator never sees it, so its fingerprints survive."""
    outcome = await task_client.submit_task({**arguments, 'planning_mode': True})
    match outcome:
        case SubmittedTask(task_id=task_id, combined=False):
            await task_client.commit_planning([task_id])
            return task_id
    logger.warning('ptodo-liveness-sweep: filing the healing task did not yield a new task: %r', outcome)
    return None


async def _heal(project_root: Path, completed: Completed, task_client: HealingTaskStore) -> PassReport:
    report = PassReport(
        exit_code=completed.exit_code,
        total_findings=completed.total_findings,
        db_dependent_findings=len(completed.findings),
        new_findings=None,
    )
    carried = await _carried_fingerprints(task_client)
    if carried is None:
        return report
    new = [finding for finding in completed.findings if finding.fingerprint not in carried]
    if not new:
        return replace(report, new_findings=0)
    filed = await _file(task_client, _healing_task_arguments(new, project_root))
    return replace(report, new_findings=len(new), filed_task_id=filed)


def _disposition(report: PassReport) -> str:
    if report.filed_task_id is not None:
        return f'filed task {report.filed_task_id}'
    return 'nothing new' if report.new_findings == 0 else 'nothing filed'


def _log_pass(report: PassReport, outcome: AuditOutcome) -> None:
    logger.info(
        'ptodo-liveness-sweep: reify-audit exit=%s outcome=%s findings=%d db_dependent=%d new=%s -> %s',
        report.exit_code, type(outcome).__name__, report.total_findings, report.db_dependent_findings,
        'unknown' if report.new_findings is None else report.new_findings, _disposition(report),
    )


async def run_ptodo_liveness_pass(
    project_root: Path,
    *,
    task_client: HealingTaskStore,
    escalation_queue: EscalationQueue | None,
    filing_claimant_run_id: str | None,
    audit_timeout_secs: float = AUDIT_TIMEOUT_SECS,
) -> PassReport:
    """One sweep: run the task-DB PTODO lanes on *project_root* and file one healing task for what is new."""
    outcome = await _audit(project_root, audit_timeout_secs)
    match outcome:
        case Completed():
            report = await _heal(project_root, outcome, task_client)
        case TasksDbRefused():
            report = PassReport(exit_code=TASKS_DB_REFUSED_EXIT)
        case AuditFailed(exit_code=exit_code):
            report = PassReport(exit_code=exit_code)
    _log_pass(report, outcome)
    return report
