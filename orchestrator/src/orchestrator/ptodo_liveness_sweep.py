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
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Protocol

from escalation.models import Escalation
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
ESCALATION_SENTINEL = '__ptodo_liveness_sweep__'
ESCALATION_ROLE = 'orchestrator-ptodo-liveness-sweep'
AUDIT_TIMEOUT_SECS = 1800.0
# The reify merge tier's cold-build guard: `timeout --kill-after=60 45m nice -n 5 cargo build --release -p reify-audit`.
BUILD_TIMEOUT_SECS = 2700.0

# reify-audit's exit code when --require-tasks-db cannot use the task DB.
TASKS_DB_REFUSED_EXIT = 255

_PTODO_PATTERN = 'PTodo'
_TITLE_CAP = 100
_SUMMARY_CAP = 200
_STDERR_TAIL_LINES = 40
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
    command: str
    stderr: str

    @property
    def exit_code(self) -> int:
        return TASKS_DB_REFUSED_EXIT

    @property
    def reason(self) -> str:
        return f'exit {TASKS_DB_REFUSED_EXIT} (task DB unusable)'


@dataclass(frozen=True)
class AuditFailed:
    """A run that proves nothing: ``exit_code`` is reify-audit's, None when it never exited on its own."""

    command: str
    exit_code: int | None
    reason: str
    stderr: str


AuditOutcome = Completed | TasksDbRefused | AuditFailed


@dataclass(frozen=True)
class PassReport:
    """What one pass saw and did; a count is None when this pass could not know it."""

    outcome: AuditOutcome
    new_findings: int | None = None
    filed_task_id: str | None = None

    @property
    def exit_code(self) -> int | None:
        return self.outcome.exit_code

    @property
    def total_findings(self) -> int | None:
        return self.outcome.total_findings if isinstance(self.outcome, Completed) else None

    @property
    def db_dependent_findings(self) -> int | None:
        return len(self.outcome.findings) if isinstance(self.outcome, Completed) else None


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


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


async def _provision(project_root: Path, build_timeout_secs: float) -> Path | AuditFailed:
    """The reify-audit release binary, built first when absent and the checkout ships its crate.

    A present binary is used as it is, however old: one too old to know --require-tasks-db exits 125, which
    surfaces like any other vacuous run.
    """
    binary = project_root / 'target' / 'release' / 'reify-audit'
    if _is_executable_file(binary):
        return binary
    manifest = project_root / 'crates' / 'reify-audit' / 'Cargo.toml'
    if not manifest.is_file():
        return AuditFailed(
            command=shlex.join(_audit_argv(binary, project_root)), exit_code=None, reason='no binary',
            stderr=f'{binary} is not an executable file, and {manifest} does not exist to build it from',
        )
    argv = ['nice', '-n', '5', 'cargo', 'build', '--release', '-p', 'reify-audit']
    built = await _run_bounded(argv, cwd=project_root, timeout_secs=build_timeout_secs)
    if built.exit_code is None:
        reason = f'build timed out after {build_timeout_secs:g}s'
    elif built.exit_code != 0:
        reason = f'build failed (exit {built.exit_code})'
    elif not _is_executable_file(binary):
        reason = f'build produced no binary at {binary}'
    else:
        return binary
    return AuditFailed(command=shlex.join(argv), exit_code=None, reason=reason, stderr=built.stderr)


def _audit_argv(binary: Path, project_root: Path) -> list[str]:
    return ['nice', '-n', '5', str(binary), '--project-root', str(project_root), '--pattern', 'PTODO',
            '--require-tasks-db']


def _classify(exited: _Exited, command: str, timeout_secs: float) -> AuditOutcome:
    if exited.exit_code is None:
        return AuditFailed(command=command, exit_code=None, reason=f'timed out after {timeout_secs:g}s', stderr='')
    if exited.exit_code == TASKS_DB_REFUSED_EXIT:
        return TasksDbRefused(command=command, stderr=exited.stderr)
    entries = _first_json_array(exited.stderr)
    if entries is None:
        return AuditFailed(
            command=command, exit_code=exited.exit_code, reason=f'exit {exited.exit_code}', stderr=exited.stderr,
        )
    return Completed(exit_code=exited.exit_code, total_findings=len(entries), findings=_db_dependent(entries))


async def _audit(project_root: Path, *, audit_timeout_secs: float, build_timeout_secs: float) -> AuditOutcome:
    binary = await _provision(project_root, build_timeout_secs)
    if isinstance(binary, AuditFailed):
        return binary
    argv = _audit_argv(binary, project_root)
    exited = await _run_bounded(argv, cwd=project_root, timeout_secs=audit_timeout_secs)
    return _classify(exited, shlex.join(argv), audit_timeout_secs)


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
    report = PassReport(outcome=completed)
    carried = await _carried_fingerprints(task_client)
    if carried is None:
        return report
    new = [finding for finding in completed.findings if finding.fingerprint not in carried]
    if not new:
        return replace(report, new_findings=0)
    filed = await _file(task_client, _healing_task_arguments(new, project_root))
    return replace(report, new_findings=len(new), filed_task_id=filed)


def _first_stderr_line(failure: TasksDbRefused | AuditFailed) -> str:
    return next((line.strip() for line in failure.stderr.splitlines() if line.strip()), '')


def _failure_summary(failure: TasksDbRefused | AuditFailed) -> str:
    first_line = _first_stderr_line(failure)
    summary = f'PTODO liveness sweep ran vacuous: reify-audit {failure.reason}'
    return elide_at_word(f'{summary}: {first_line}' if first_line else summary, _SUMMARY_CAP)


def _failure_detail(failure: TasksDbRefused | AuditFailed, project_root: Path) -> str:
    tail = '\n'.join(failure.stderr.splitlines()[-_STDERR_TAIL_LINES:]) or '(empty)'
    return (
        f'Command: {failure.command}\n'
        f'Project root: {project_root}\n'
        f'Outcome: {failure.reason}\n'
        'No healing task was filed: this run is no evidence that the task-DB PTODO lanes are clean.\n\n'
        f'stderr (last {_STDERR_TAIL_LINES} lines):\n{tail}'
    )


_SUGGESTED_ACTION = (
    "See OPERATIONS.md 'The PTODO liveness sweep (reify)'. Exit 255: the quoted stderr names the task DB path "
    'reify-audit could not use. Exit 125: read the quoted stderr (a known cause is reify task 10211, '
    'fused-memory refusing get_tasks with_subtasks). A build failure: fix the reify-audit release build on main. '
    'The next completed run resolves this record by itself.'
)


def _surface_failure(
    queue: EscalationQueue | None,
    failure: TasksDbRefused | AuditFailed,
    project_root: Path,
    filing_claimant_run_id: str | None,
) -> None:
    """Open, or amend while it persists, the ONE escalation saying the sweep ran vacuous."""
    if queue is None:
        logger.warning(
            'ptodo-liveness-sweep: ran vacuous, reify-audit %s: %s (no escalation queue is wired)',
            failure.reason, _first_stderr_line(failure),
        )
        return
    summary = _failure_summary(failure)
    detail = _failure_detail(failure, project_root)
    pending = queue.get_by_task(ESCALATION_SENTINEL, status='pending', agent_role=ESCALATION_ROLE)
    if pending:
        queue.amend(pending[0].id, summary=summary, detail=detail, agent_role=ESCALATION_ROLE)
        return
    queue.submit(Escalation(
        id=queue.make_id(ESCALATION_SENTINEL),
        task_id=ESCALATION_SENTINEL,
        agent_role=ESCALATION_ROLE,
        severity='blocking',
        category='infra_issue',
        summary=summary,
        detail=detail,
        suggested_action=_SUGGESTED_ACTION,
        level=1,
        filing_claimant_run_id=filing_claimant_run_id,
    ))


def _resolve_pending(queue: EscalationQueue | None) -> None:
    if queue is None:
        return
    for escalation in queue.get_by_task(ESCALATION_SENTINEL, status='pending', agent_role=ESCALATION_ROLE):
        queue.resolve(
            escalation.id,
            'auto-resolved: reify-audit completed a PTODO task-DB run',
            resolved_by=ESCALATION_ROLE,
            resolution_class='benign',
        )


def _disposition(report: PassReport) -> str:
    if isinstance(report.outcome, TasksDbRefused | AuditFailed):
        return f'vacuous ({report.outcome.reason}), nothing filed'
    if report.filed_task_id is not None:
        return f'filed task {report.filed_task_id}'
    return 'nothing new' if report.new_findings == 0 else 'nothing filed'


def _count(value: int | None) -> int | str:
    return 'unknown' if value is None else value


def _log_pass(report: PassReport) -> None:
    logger.info(
        'ptodo-liveness-sweep: reify-audit exit=%s outcome=%s findings=%s db_dependent=%s new=%s -> %s',
        report.exit_code, type(report.outcome).__name__, _count(report.total_findings),
        _count(report.db_dependent_findings), _count(report.new_findings), _disposition(report),
    )


async def run_ptodo_liveness_pass(
    project_root: Path,
    *,
    task_client: HealingTaskStore,
    escalation_queue: EscalationQueue | None,
    filing_claimant_run_id: str | None,
    audit_timeout_secs: float = AUDIT_TIMEOUT_SECS,
    build_timeout_secs: float = BUILD_TIMEOUT_SECS,
) -> PassReport:
    """One sweep: run the task-DB PTODO lanes on *project_root* and file one healing task for what is new.

    A run that proves nothing files no task and holds the one infra escalation open instead.
    """
    outcome = await _audit(
        project_root, audit_timeout_secs=audit_timeout_secs, build_timeout_secs=build_timeout_secs,
    )
    match outcome:
        case Completed():
            report = await _heal(project_root, outcome, task_client)
            _resolve_pending(escalation_queue)
        case TasksDbRefused() | AuditFailed():
            report = PassReport(outcome=outcome)
            _surface_failure(escalation_queue, outcome, project_root, filing_claimant_run_id)
    _log_pass(report)
    return report
