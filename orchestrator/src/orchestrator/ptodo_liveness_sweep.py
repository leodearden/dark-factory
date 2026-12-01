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
from enum import StrEnum
from itertools import groupby
from pathlib import Path
from typing import Protocol

from escalation.amendments import RepeatScope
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
FILING_ESCALATION_ROLE = 'orchestrator-ptodo-liveness-sweep-filing'
AUDIT_TIMEOUT_SECS = 1800.0
# The reify merge tier's cold-build guard: `timeout --kill-after=60 45m nice -n 5 cargo build --release -p reify-audit`.
BUILD_TIMEOUT_SECS = 2700.0

# reify-audit's exit code when --require-tasks-db cannot use the task DB.
TASKS_DB_REFUSED_EXIT = 255

_PTODO_PATTERN = 'PTodo'
_TITLE_CAP = 100
_SUMMARY_CAP = 200
_STDERR_TAIL_LINES = 40
# fused-memory elides a find_tasks_by_metadata row over 48,000 bytes
# (fused-memory/src/fused_memory/server/tools.py::RESULT_BYTE_BUDGET), so a carrier's set stays well inside it.
_CARRIER_FINGERPRINT_BYTES = 32_000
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


class Severity(StrEnum):
    """reify crates/reify-audit/src/model.rs::Severity."""

    LOW = 'Low'
    MEDIUM = 'Medium'
    HIGH = 'High'


@dataclass(frozen=True)
class PtodoFinding:
    """One task-DB-dependent PTodo finding; ``path`` is reify's ``task_id`` (a file, or a task id)."""

    path: str
    severity: Severity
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


def _is_located_in_tree(path: str, evidence: list) -> bool:
    return any(
        isinstance(item, dict) and isinstance(item.get('File'), dict) and item['File'].get('path') == path
        for item in evidence
    )


def _read_entry(entry: object) -> tuple[str, PtodoFinding] | None:
    """One findings-array entry as (pattern, finding), or None when it lacks reify's ``model.rs::Finding`` shape."""
    if not isinstance(entry, dict):
        return None
    pattern, path, severity, summary = (entry.get(key) for key in ('pattern', 'task_id', 'severity', 'summary'))
    evidence = entry.get('evidence', [])
    if not (
        isinstance(pattern, str) and isinstance(path, str) and isinstance(summary, str)
        and isinstance(severity, str) and severity in Severity and isinstance(evidence, list)
    ):
        return None
    return pattern, PtodoFinding(
        path=path, severity=Severity(severity), summary=summary,
        located_in_tree=_is_located_in_tree(path, evidence),
    )


def _db_dependent(entries: list) -> tuple[PtodoFinding, ...] | None:
    """The array's DB-dependent PTodo findings, or None when any entry is unreadable."""
    read = [_read_entry(entry) for entry in entries]
    readable = [pair for pair in read if pair is not None]
    if len(readable) < len(read):
        return None
    return tuple(
        finding for pattern, finding in readable
        if pattern == _PTODO_PATTERN and finding.kind not in STRUCTURAL_KINDS
    )


def parse_audit_findings(stderr: str) -> tuple[PtodoFinding, ...] | None:
    """The DB-dependent PTodo findings on reify-audit's stderr, or None when it carries no readable findings array."""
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


VacuousOutcome = TasksDbRefused | AuditFailed
AuditOutcome = Completed | VacuousOutcome


@dataclass(frozen=True)
class FilingFailed:
    """Why a completed run filed nothing for findings it could not prove carried."""

    reason: str


@dataclass(frozen=True)
class PassReport:
    """What one pass saw and did; a count is None when this pass could not know it."""

    outcome: AuditOutcome
    new_findings: int | None = None
    filed_task_id: str | None = None
    filing_failure: FilingFailed | None = None

    @property
    def exit_code(self) -> int | None:
        return self.outcome.exit_code

    @property
    def total_findings(self) -> int | None:
        return None if isinstance(self.outcome, VacuousOutcome) else self.outcome.total_findings

    @property
    def db_dependent_findings(self) -> int | None:
        return None if isinstance(self.outcome, VacuousOutcome) else len(self.outcome.findings)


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
    findings = _db_dependent(entries)
    if findings is None:
        return AuditFailed(
            command=command, exit_code=exited.exit_code,
            reason=f'exit {exited.exit_code} with an unreadable findings array', stderr=exited.stderr,
        )
    return Completed(exit_code=exited.exit_code, total_findings=len(entries), findings=findings)


async def _audit(project_root: Path, *, audit_timeout_secs: float, build_timeout_secs: float) -> AuditOutcome:
    binary = await _provision(project_root, build_timeout_secs)
    if isinstance(binary, AuditFailed):
        return binary
    argv = _audit_argv(binary, project_root)
    exited = await _run_bounded(argv, cwd=project_root, timeout_secs=audit_timeout_secs)
    return _classify(exited, shlex.join(argv), audit_timeout_secs)


def _is_fingerprint_set(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(held, str) for held in value)


async def _carried_fingerprints(task_client: HealingTaskStore) -> set[str] | FilingFailed:
    """Every fingerprint an open healing task carries, releasing any carrier a failed filing left deferred.

    One unreadable carrier fails the whole read: taking its set as empty would file its findings again.
    """
    rows, error = await task_client.find_tasks_by_metadata(
        FINGERPRINTS_KEY, None, sorted(ACTIVE), include_value=True,
    )
    if error is not None:
        return FilingFailed(f'could not read the open healing tasks ({error})')
    deferred = [str(row['task_id']) for row in rows if row.get('status') == TaskStatus.DEFERRED]
    if deferred:
        await task_client.commit_planning(deferred)
    unreadable = [
        str(row.get('task_id')) for row in rows
        if row.get('truncated_value') or not _is_fingerprint_set(row.get('matched_value'))
    ]
    if unreadable:
        return FilingFailed(
            f'could not read the {FINGERPRINTS_KEY} of open healing task {", ".join(unreadable)} '
            '(elided, or not a list of strings)',
        )
    return {held for row in rows for held in row['matched_value']}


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


def _carrier_batch(ordered: Sequence[PtodoFinding]) -> list[PtodoFinding]:
    """The longest prefix of *ordered* whose fingerprints one carrier's lookup row can return, never less than one."""
    batch: list[PtodoFinding] = []
    size = len('[]')
    for finding in ordered:
        size += len(json.dumps(finding.fingerprint).encode('utf-8')) + (len(', ') if batch else 0)
        if batch and size > _CARRIER_FINGERPRINT_BYTES:
            break
        batch.append(finding)
    return batch


def _plural(count: int, noun: str) -> str:
    return f'{count} {noun}{"s" if count != 1 else ""}'


def _healing_task_arguments(new: Sequence[PtodoFinding], project_root: Path) -> dict:
    batch = _carrier_batch(sorted(new, key=lambda finding: (not finding.located_in_tree, finding.path)))
    locations = list(dict.fromkeys(_heading(finding).removeprefix('### ') for finding in batch))
    sections = [
        '\n'.join([heading, *(f'- [{finding.severity}] {finding.summary}' for finding in group)])
        for heading, group in groupby(batch, key=_heading)
    ]
    count = len(batch)
    remainder = (
        f' This task carries {count} of them; the next pass files the rest.' if count < len(new) else ''
    )
    description = '\n\n'.join([
        f'The PTODO liveness sweep (`reify-audit --pattern PTODO --require-tasks-db` on the main checkout) '
        f'found {_plural(len(new), "task-DB-dependent finding")} that no open healing task carries.{remainder}',
        _RUBRIC,
        '## Findings',
        *sections,
    ])
    return {
        'title': elide_at_word(
            f'Heal {_plural(count, "PTODO liveness finding")}: {", ".join(locations)}', _TITLE_CAP,
        ),
        'description': description,
        'priority': 'medium' if any(finding.severity == Severity.HIGH for finding in batch) else 'low',
        'project_root': str(project_root),
        'metadata': {
            'spawn_context': SPAWN_CONTEXT,
            FINGERPRINTS_KEY: sorted({finding.fingerprint for finding in batch}),
            'files': sorted({finding.path for finding in batch if finding.located_in_tree}),
        },
    }


async def _file(task_client: HealingTaskStore, arguments: dict) -> str | FilingFailed:
    """File *arguments* in planning mode and release it; the curator never sees it, so its fingerprints survive."""
    outcome = await task_client.submit_task({**arguments, 'planning_mode': True})
    match outcome:
        case SubmittedTask(task_id=task_id, combined=False):
            await task_client.commit_planning([task_id])
            return task_id
    return FilingFailed(f'filing the healing task yielded no new task ({outcome!r})')


async def _heal(project_root: Path, completed: Completed, task_client: HealingTaskStore) -> PassReport:
    report = PassReport(outcome=completed)
    carried = await _carried_fingerprints(task_client)
    if isinstance(carried, FilingFailed):
        return replace(report, filing_failure=carried)
    new = [finding for finding in completed.findings if finding.fingerprint not in carried]
    if not new:
        return replace(report, new_findings=0)
    filed = await _file(task_client, _healing_task_arguments(new, project_root))
    if isinstance(filed, FilingFailed):
        return replace(report, new_findings=len(new), filing_failure=filed)
    return replace(report, new_findings=len(new), filed_task_id=filed)


@dataclass(frozen=True)
class _Alarm:
    """The one pending escalation *role* holds on the sweep's sentinel while a failure persists."""

    role: str
    summary: str
    detail: str
    suggested_action: str


def _first_stderr_line(failure: VacuousOutcome) -> str:
    return next((line.strip() for line in failure.stderr.splitlines() if line.strip()), '')


def _failure_summary(failure: VacuousOutcome) -> str:
    first_line = _first_stderr_line(failure)
    summary = f'PTODO liveness sweep ran vacuous: reify-audit {failure.reason}'
    return f'{summary}: {first_line}' if first_line else summary


def _failure_detail(failure: VacuousOutcome, project_root: Path) -> str:
    tail = '\n'.join(failure.stderr.splitlines()[-_STDERR_TAIL_LINES:]) or '(empty)'
    return (
        f'Command: {failure.command}\n'
        f'Project root: {project_root}\n'
        f'Outcome: {failure.reason}\n'
        'No healing task was filed: this run is no evidence that the task-DB PTODO lanes are clean.\n\n'
        f'stderr (last {_STDERR_TAIL_LINES} lines):\n{tail}'
    )


_VACUOUS_ACTION = (
    "See OPERATIONS.md 'The PTODO liveness sweep (reify)'. Exit 255: the quoted stderr names the task DB path "
    'reify-audit could not use. Any other exit, or an unreadable findings array: read the quoted stderr. '
    'A build failure: fix the reify-audit release build on main. The next completed run resolves this record by itself.'
)

_FILING_ACTION = (
    "See OPERATIONS.md 'The PTODO liveness sweep (reify)'. The outcome names the task-store read or the "
    'submit_task refusal that stopped the filing. The next completed run that files what is new, or finds '
    'nothing new, resolves this record by itself.'
)


def _vacuous_alarm(failure: VacuousOutcome, project_root: Path) -> _Alarm:
    return _Alarm(
        role=ESCALATION_ROLE,
        summary=_failure_summary(failure),
        detail=_failure_detail(failure, project_root),
        suggested_action=_VACUOUS_ACTION,
    )


def _filing_alarm(report: PassReport, failure: FilingFailed, project_root: Path) -> _Alarm:
    return _Alarm(
        role=FILING_ESCALATION_ROLE,
        summary=f'PTODO liveness sweep filed no healing task: {failure.reason}',
        detail=(
            f'Project root: {project_root}\n'
            f'Outcome: {failure.reason}\n'
            f'reify-audit completed (exit {report.exit_code}) with {_count(report.db_dependent_findings)} '
            f'task-DB-dependent findings, {_count(report.new_findings)} of them carried by no open healing task. '
            'None was filed, so they stay unhealed until a pass files them.'
        ),
        suggested_action=_FILING_ACTION,
    )


def _raise_alarm(queue: EscalationQueue | None, alarm: _Alarm, filing_claimant_run_id: str | None) -> None:
    """Open *alarm*'s escalation, or amend it while it is still pending."""
    if queue is None:
        logger.warning('ptodo-liveness-sweep: %s (no escalation queue is wired)', alarm.summary)
        return
    summary = elide_at_word(alarm.summary, _SUMMARY_CAP)
    pending = queue.get_by_task(ESCALATION_SENTINEL, status='pending', agent_role=alarm.role)
    if pending:
        queue.amend(
            pending[0].id, summary=summary, detail=alarm.detail, agent_role=alarm.role,
            repeat_scope=RepeatScope.ROLE_LATEST,
        )
        return
    queue.submit(Escalation(
        id=queue.make_id(ESCALATION_SENTINEL),
        task_id=ESCALATION_SENTINEL,
        agent_role=alarm.role,
        severity='blocking',
        category='infra_issue',
        summary=summary,
        detail=alarm.detail,
        suggested_action=alarm.suggested_action,
        level=1,
        filing_claimant_run_id=filing_claimant_run_id,
    ))


def _clear_alarm(queue: EscalationQueue | None, role: str, resolution: str) -> None:
    if queue is None:
        return
    for escalation in queue.get_by_task(ESCALATION_SENTINEL, status='pending', agent_role=role):
        queue.resolve(escalation.id, resolution, resolved_by=role, resolution_class='benign')


def _disposition(report: PassReport) -> str:
    if isinstance(report.outcome, VacuousOutcome):
        return f'vacuous ({report.outcome.reason}), nothing filed'
    if report.filing_failure is not None:
        return f'{report.filing_failure.reason}, nothing filed'
    if report.filed_task_id is not None:
        return f'filed task {report.filed_task_id}'
    return 'nothing new'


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

    A run that proves nothing files no task and holds the vacuous-run escalation open instead; a completed run
    whose new findings could not be filed holds the filing escalation open.
    """
    outcome = await _audit(
        project_root, audit_timeout_secs=audit_timeout_secs, build_timeout_secs=build_timeout_secs,
    )
    if isinstance(outcome, VacuousOutcome):
        report = PassReport(outcome=outcome)
        _raise_alarm(escalation_queue, _vacuous_alarm(outcome, project_root), filing_claimant_run_id)
    else:
        report = await _heal(project_root, outcome, task_client)
        _clear_alarm(escalation_queue, ESCALATION_ROLE, 'auto-resolved: reify-audit completed a PTODO task-DB run')
        if report.filing_failure is None:
            _clear_alarm(
                escalation_queue, FILING_ESCALATION_ROLE,
                'auto-resolved: a completed PTODO liveness pass filed what was new',
            )
        else:
            _raise_alarm(
                escalation_queue, _filing_alarm(report, report.filing_failure, project_root), filing_claimant_run_id,
            )
    _log_pass(report)
    return report
