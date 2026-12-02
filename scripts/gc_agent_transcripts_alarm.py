#!/usr/bin/env python3
"""File one escalate_info per alarm reason in the transcript-retention sweep's JSON report, read on stdin.

scripts/gc_agent_transcripts.py always exits 0, so its one-line report is the
only signal; scripts/transcript-retention-sweep.sh feeds it here on stdin. The
report is this module's whole interface: it never consults an exit status and
never imports the sweep. Operator view: OPERATIONS.md §"Transcript retention
sweep (01:15)". A dry run (--check, or a report the sweep printed under
--check) prints what it would file and posts nothing, exiting 3 when there is
anything: scripts/install-transcript-retention-sweep-timer.sh refuses to arm
the timer on that. Otherwise exit 0 when every due escalation landed or none
was due, 2 when any was not posted.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import enum
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO, TypedDict

import _checkout as _checkout
from dashboard.config import discover_root_escalation_url
from shared.mcp_post import mcp_server_base
from shared.mcp_session import SyncMcpSession
from shared.project_layout import default_project_root

TASK_ID = 'transcript-retention-sweep'
AGENT_ROLE = 'transcript-retention-sweep'
UNIT = 'transcript-retention-sweep.service'
EXIT_POSTED = 0
EXIT_NOT_POSTED = 2
EXIT_WOULD_FILE = 3
FAILED_PATHS_SHOWN = 20
POST_TIMEOUT_SECS = 30.0
_LOG_PREFIX = 'gc_agent_transcripts_alarm:'
_RUNBOOK = 'Runbook: OPERATIONS.md §"Transcript retention sweep (01:15)"'
_READ_THE_RUN = f'Read the run: journalctl --user -u {UNIT}'
_RE_DERIVE = (
    'Re-derive the cap: record the observed peak in '
    'scripts/gc_agent_transcripts.py::MEASURED_PEAK_PER_DAY (upward-only), size the cap with '
    'scripts/gc_agent_transcripts.py::required_max_task_dirs, and raise DEFAULT_MAX_TASK_DIRS, '
    'RetentionConfig.max_task_dirs and every other site `git grep -n max_task_dirs` finds in ONE '
    'commit. Rulings: plans/transcript-preservation-seam-prd.md D8, D11.'
)

Poster = Callable[[str, Mapping[str, object]], object]
"""``poster(base_url, arguments)`` delivers one escalate_info and raises on failure."""


class Evidence(TypedDict):
    observation: str
    measured_at: str
    ref: str


class EscalationArguments(TypedDict):
    """The escalate_info arguments one alarm files."""

    task_id: str
    agent_role: str
    category: str
    severity: str
    summary: str
    detail: str
    evidence: list[Evidence]


class NoEscalationServer(LookupError):
    """The factory checkout configures no escalation server to post to."""


class ReportUnreadable(ValueError):
    """The input is not a sweep report carrying every field the alarm reads."""


@dataclasses.dataclass(frozen=True)
class CountCap:
    """The report's count_cap fields the alarm reads."""

    bound: bool
    age_axis_disabled: bool
    max_task_dirs: int
    truncated: int
    effective_window_days: float | None


@dataclasses.dataclass(frozen=True)
class DerivedBound:
    """The report's derived_bound fields the alarm reads."""

    breached: bool
    peak_per_day: int | None
    complete_days: int | None
    safety_factor: float
    required_max_task_dirs: int | None
    max_task_dirs: int


@dataclasses.dataclass(frozen=True)
class GcReport:
    """The fields of one sweep report the alarm reads."""

    root: str
    check: bool
    max_age_days: int
    failed: int
    failed_paths: tuple[str, ...]
    count_cap: CountCap
    derived_bound: DerivedBound


@dataclasses.dataclass(frozen=True)
class _Block:
    """One JSON object of the report, read with type checks that name the offending key."""

    name: str
    fields: Mapping[str, object]

    def _path(self, key: str) -> str:
        return f'{self.name}.{key}' if self.name else key

    def _get(self, key: str) -> object:
        if key not in self.fields:
            raise ReportUnreadable(f'the report has no {self._path(key)}')
        return self.fields[key]

    def _wrong(self, key: str, expected: str) -> ReportUnreadable:
        return ReportUnreadable(f'the report\'s {self._path(key)} is {self.fields[key]!r}, not {expected}')

    def block(self, key: str) -> _Block:
        value = self._get(key)
        if not isinstance(value, dict):
            raise self._wrong(key, 'an object')
        return _Block(self._path(key), value)

    def boolean(self, key: str) -> bool:
        value = self._get(key)
        if not isinstance(value, bool):
            raise self._wrong(key, 'a boolean')
        return value

    def integer(self, key: str) -> int:
        value = self.optional_integer(key)
        if value is None:
            raise self._wrong(key, 'an integer')
        return value

    def optional_integer(self, key: str) -> int | None:
        value = self._get(key)
        if value is None:
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise self._wrong(key, 'an integer or null')

    def number(self, key: str) -> float:
        value = self.optional_number(key)
        if value is None:
            raise self._wrong(key, 'a number')
        return value

    def optional_number(self, key: str) -> float | None:
        value = self._get(key)
        if value is None:
            return None
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        raise self._wrong(key, 'a number or null')

    def text(self, key: str) -> str:
        value = self._get(key)
        if not isinstance(value, str):
            raise self._wrong(key, 'a string')
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        value = self._get(key)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise self._wrong(key, 'a list of strings')
        return tuple(value)


def parse_report(text: str) -> GcReport:
    """The sweep's one JSON report line as a typed value; ReportUnreadable names what is missing or malformed."""
    if not text.strip():
        raise ReportUnreadable('the sweep printed no report')
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReportUnreadable(f'the report is not JSON: {exc}') from exc
    if not isinstance(raw, dict):
        raise ReportUnreadable(f'the report is a JSON {type(raw).__name__}, not an object')
    top = _Block('', raw)
    count_cap = top.block('count_cap')
    derived = top.block('derived_bound')
    return GcReport(
        root=top.text('root'),
        check=top.boolean('check'),
        max_age_days=top.block('caps').integer('max_age_days'),
        failed=top.integer('failed'),
        failed_paths=top.texts('failed_paths'),
        count_cap=CountCap(
            bound=count_cap.boolean('bound'),
            age_axis_disabled=count_cap.boolean('age_axis_disabled'),
            max_task_dirs=count_cap.integer('max_task_dirs'),
            truncated=count_cap.integer('truncated'),
            effective_window_days=count_cap.optional_number('effective_window_days'),
        ),
        derived_bound=DerivedBound(
            breached=derived.boolean('breached'),
            peak_per_day=derived.optional_integer('peak_per_day'),
            complete_days=derived.optional_integer('complete_days'),
            safety_factor=derived.number('safety_factor'),
            required_max_task_dirs=derived.optional_integer('required_max_task_dirs'),
            max_task_dirs=derived.integer('max_task_dirs'),
        ),
    )


class AlarmKind(enum.Enum):
    """Why the alarm files, each with the escalation category it files under."""

    REPORT_UNREADABLE = ('report-unreadable', 'infra_issue')
    PRUNE_FAILURES = ('prune-failures', 'infra_issue')
    WINDOW_TRUNCATED = ('window-truncated', 'risk_identified')
    DERIVED_BOUND_BREACHED = ('derived-bound-breached', 'risk_identified')

    def __init__(self, slug: str, category: str) -> None:
        self.slug = slug
        self.category = category


@dataclasses.dataclass(frozen=True)
class Alarm:
    """One reason to escalate, worded for the escalation queue."""

    kind: AlarmKind
    summary: str
    detail: str


def unreadable_alarm(error: ReportUnreadable) -> Alarm:
    """The alarm for input that is not a readable report: the never-raising sweep did not run to its report."""
    return Alarm(
        kind=AlarmKind.REPORT_UNREADABLE,
        summary=f'transcript retention sweep left no readable report: {error}',
        detail='\n'.join([
            'scripts/gc_agent_transcripts.py never raises and always prints one JSON report line, so a '
            'missing or malformed report means it started but did not run to the end: it failed on '
            'import, say, or was killed. Nothing was pruned or measured as far as this alarm knows.',
            _READ_THE_RUN,
            f'Re-run it: systemctl --user start {UNIT}',
            _RUNBOOK,
        ]),
    )


def _prune_failures(report: GcReport) -> Alarm:
    shown = report.failed_paths[:FAILED_PATHS_SHOWN]
    hidden = len(report.failed_paths) - len(shown)
    lines = [
        f'The sweep could not delete these task dirs under {report.root}; each failure is logged at '
        'WARNING with its errno. Their siblings were still pruned, and the next nightly run retries them.',
        *shown,
    ]
    if hidden > 0:
        lines.append(f'... and {hidden} more: journalctl --user -u {UNIT}')
    lines += [_READ_THE_RUN, _RUNBOOK]
    return Alarm(
        kind=AlarmKind.PRUNE_FAILURES,
        summary=f'transcript retention sweep failed to delete {report.failed} task dir(s) under {report.root}',
        detail='\n'.join(lines),
    )


def _window_days(days: float | None) -> str:
    return 'unknown' if days is None else f'{days:.1f}'


def _window_truncated(report: GcReport) -> Alarm:
    cap = report.count_cap
    window = _window_days(cap.effective_window_days)
    return Alarm(
        kind=AlarmKind.WINDOW_TRUNCATED,
        summary=(
            f'transcript retention count cap bound: max_task_dirs={cap.max_task_dirs} dropped '
            f'{cap.truncated} dir(s) the {report.max_age_days}-day age policy keeps; the archive now '
            f'holds {window} days'
        ),
        detail='\n'.join([
            f'The count axis prunes oldest-first, so it truncated the retention window of {report.root} '
            f'from the forensic end: {window} days kept against max_age_days={report.max_age_days}.',
            _RE_DERIVE,
            _READ_THE_RUN,
            _RUNBOOK,
        ]),
    )


def _derived_bound_breached(report: GcReport) -> Alarm:
    bound = report.derived_bound
    return Alarm(
        kind=AlarmKind.DERIVED_BOUND_BREACHED,
        summary=(
            f'transcript retention count cap is below its derived bound: a peak of '
            f'{bound.peak_per_day}/day needs max_task_dirs >= {bound.required_max_task_dirs}, the cap is '
            f'{bound.max_task_dirs}'
        ),
        detail='\n'.join([
            f'Over {bound.complete_days} complete days of {report.root} the busiest day archived '
            f'{bound.peak_per_day} task dirs. Holding a full max_age_days={report.max_age_days} window at '
            f'that peak with safety factor {bound.safety_factor:g} needs {bound.required_max_task_dirs} '
            f'dirs; max_task_dirs is {bound.max_task_dirs}. The cap may not have bound yet (count_cap '
            'says whether it has): this is the warning before it truncates the window.',
            _RE_DERIVE,
            _READ_THE_RUN,
            _RUNBOOK,
        ]),
    )


def alarms(report: GcReport) -> tuple[Alarm, ...]:
    """Every reason *report* gives to escalate, one alarm each; a clean report gives none."""
    due: list[Alarm] = []
    if report.failed > 0:
        due.append(_prune_failures(report))
    if report.count_cap.bound and not report.count_cap.age_axis_disabled:
        due.append(_window_truncated(report))
    if report.derived_bound.breached:
        due.append(_derived_bound_breached(report))
    return tuple(due)


def escalation_arguments(alarm: Alarm, *, now: datetime.datetime) -> EscalationArguments:
    """The one escalate_info *alarm* files, measured at *now*."""
    return {
        'task_id': TASK_ID,
        'agent_role': AGENT_ROLE,
        'category': alarm.kind.category,
        'severity': 'info',
        'summary': alarm.summary,
        'detail': alarm.detail,
        'evidence': [{'observation': alarm.summary, 'measured_at': now.isoformat(), 'ref': alarm.kind.slug}],
    }


def default_escalation_url(factory_root: Path) -> str:
    """The escalation MCP URL *factory_root*'s orchestrator config names; NoEscalationServer when it names none."""
    url = discover_root_escalation_url(factory_root)
    if url is None:
        raise NoEscalationServer(
            f'{factory_root}: no escalation server is configured '
            '(escalation.port in its dark-factory-orchestrator.yaml)'
        )
    return url


def _post(base_url: str, arguments: Mapping[str, object]) -> object:
    with SyncMcpSession(base_url, client_name=AGENT_ROLE, timeout=POST_TIMEOUT_SECS) as session:
        return session.call_tool('escalate_info', arguments)


def _not_posted(why: str, exc: Exception) -> int:
    print(f'{_LOG_PREFIX} not posted: {why}: {exc.__class__.__name__}: {exc}', file=sys.stderr)
    return EXIT_NOT_POSTED


def _deliver(target: str, arguments: EscalationArguments, poster: Poster) -> int:
    try:
        reply = poster(mcp_server_base(target), arguments)
    except Exception as exc:
        return _not_posted(f'{target} was not reached', exc)
    if isinstance(reply, Mapping) and 'error' in reply:
        print(f'{_LOG_PREFIX} {target} refused the escalation: {reply["error"]}', file=sys.stderr)
        return EXIT_NOT_POSTED
    return EXIT_POSTED


def _due(text: str) -> tuple[tuple[Alarm, ...], bool]:
    """The alarms *text* raises, and whether its report says the sweep ran under --check."""
    try:
        report = parse_report(text)
    except ReportUnreadable as exc:
        return (unreadable_alarm(exc),), False
    return alarms(report), report.check


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="File one escalation per alarm reason in the transcript-retention sweep's report (stdin).",
        epilog=(
            'Exit codes: 0 every due escalation landed, or none was due; 2 one was not posted; '
            '3 a dry run would have filed one.'
        ),
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='A dry run: print what would be filed and post nothing, whatever the report says.',
    )
    parser.add_argument(
        '--escalation-url',
        default=None,
        help="The escalation server's MCP URL (default: the one --factory-root's orchestrator config names).",
    )
    parser.add_argument(
        '--factory-root',
        type=Path,
        default=None,
        help='The factory checkout whose orchestrator config names the escalation server (default: the main checkout).',
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO = sys.stdin,
    poster: Poster | None = None,
) -> int:
    """CLI entry point: journal every alarm's summary first, so it stands even when its post fails, then post each."""
    args = _parser().parse_args(argv)
    due, report_is_dry_run = _due(stdin.read())
    if args.check or report_is_dry_run:
        for alarm in due:
            print(f'{_LOG_PREFIX} would file: {alarm.summary}', file=sys.stderr)
        return EXIT_WOULD_FILE if due else EXIT_POSTED
    if not due:
        return EXIT_POSTED
    for alarm in due:
        print(f'{_LOG_PREFIX} {alarm.summary}', file=sys.stderr, flush=True)
    try:
        target = args.escalation_url or default_escalation_url(args.factory_root or default_project_root())
    except Exception as exc:
        return _not_posted('the factory escalation server could not be found', exc)
    now = datetime.datetime.now(datetime.UTC)
    codes = [_deliver(target, escalation_arguments(alarm, now=now), poster or _post) for alarm in due]
    return EXIT_POSTED if all(code == EXIT_POSTED for code in codes) else EXIT_NOT_POSTED


if __name__ == '__main__':
    sys.exit(main())
