#!/usr/bin/env python3
"""Whether the consolidation adjudicator's code is running, live and clean, and whether its rejections need Leo.

Three checks, each printing ONE JSON line ``{check, verdict, reasons, producers,
read}`` and exiting 0 when the verdict is ``pass``, else 1:

  code-live    any of the project's five newest Stage 1 summaries carries the
               adjudicator identity the executor publishes on every cycle
  live-clean   the executor summary says mode ``live``, its identity holds a
               ``pass`` calibration, and no watched record is open
  rejections   the monthly alarm over the project's ruled proposals: it holds
               while the service is not live or too few were ruled, else
               every threshold in --thresholds must hold

The "executor summary" is the newest of those five summaries carrying the
identity: the harness writes a backstop summary without executor stats when
Stage 1 raised early, so the newest row alone can say nothing. A project with no
Stage 1 summary at all fails every check as ``no_producer`` (INV-13), a window
with no executor summary fails live-clean and rejections as
``no_executor_stats``, a missing recon queue fails live-clean and a live
rejections as ``queue_unreadable``, and ``reasons`` lists every failed
condition, not only the first.

Standard library only: the predicate runner calls it with the system
interpreter. It reads the fused-memory server's recon ledger and recon
escalation queue read-only, and the fused-memory vocabulary it needs is
mirrored below, each value pinned against its home by
scripts/tests/test_check_auto_consolidation.py. The ledger is the
one file of every project the server serves: ``--project-root`` only finds it,
and ``--project-id`` picks the project.

EXIT CODES
  0  pass
  1  fail, including a ledger that could not be read or a project id that could not be derived
  2  usage error, with nothing on stdout

Design: plans/consolidation-adjudicator-prd.md N8 (task chi), gates Gamma and phi,
chain rho2.

Usage
-----
  python3 scripts/check_auto_consolidation.py code-live
  python3 scripts/check_auto_consolidation.py live-clean --project-id dark_factory
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import _checkout as _checkout
from escalation.categories import EscalationCategory
from escalation.dedupe import compute_content_fingerprint
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.project_id import project_id_for_root
from shared.project_layout import (
    CheckoutRootError,
    default_project_root,
    main_checkout_of,
    reconciliation_escalation_queue_dir,
    reconciliation_ledger_db,
)
from shared.sqlite_readonly import connect_readonly

EXIT_PASS = 0
EXIT_FAIL = 1

#: The category the executor files every record under.
REFUSED_CATEGORY = EscalationCategory.RECON_AUTO_CONSOLIDATION_REFUSED

#: How many of the project's newest Stage 1 summaries the executor summary is looked for in.
SUMMARY_WINDOW = 5

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[1] / 'fused-memory' / 'config' / 'consolidation-review.yaml'

# Mirrored fused-memory vocabulary; each value's home is named beside it.
#: fused_memory/reconciliation/recon_pool_map.py::CYCLE_SUMMARY_KIND
CYCLE_SUMMARY_KIND = 'cycle_summary'
#: fused_memory/models/reconciliation.py::StageId.memory_consolidator
STAGE1_FLAG_TYPE = 'memory_consolidator'
#: fused_memory/reconciliation/summary_pool.py::write_cycle_summary (the state it writes)
SUMMARY_STATE = 'active'
#: fused_memory/reconciliation/consolidation_auto_executor.py::auto_consolidation_initial_stats
IDENTITY_STAT = 'auto_consolidation_adjudicator_identity'
#: fused_memory/reconciliation/consolidation_auto_executor.py::auto_consolidation_initial_stats
MODE_STAT = 'auto_consolidation_mode'
#: fused_memory/reconciliation/recon_ledger.py::SERVICE_SCOPE_PROJECT_ID
SERVICE_SCOPE_PROJECT_ID = '(service)'
#: fused_memory/reconciliation/consolidation_proposal.py::RECORD_KIND_ADJUDICATOR_CALIBRATION
RECORD_KIND_ADJUDICATOR_CALIBRATION = 'consolidation_adjudicator_calibration'
#: fused_memory/reconciliation/consolidation_proposal.py::RECORD_KIND_CONSOLIDATION_PROPOSAL
RECORD_KIND_CONSOLIDATION_PROPOSAL = 'consolidation_proposal'
#: fused_memory/reconciliation/consolidation_auto_switches.py::AutoMode.live
LIVE_MODE = 'live'
#: fused_memory/reconciliation/consolidation_adjudicator_calibration.py::CalibrationState.PASS
PASS_STATE = 'pass'
#: fused_memory/reconciliation/consolidation_adjudicator_calibration.py::CalibrationFinding.adjudicator_calibration_stalled
CALIBRATION_STALLED = 'adjudicator_calibration_stalled'
#: fused_memory/reconciliation/consolidation_adjudicator_calibration.py::CalibrationFinding.adjudicator_eval_set_invalid
EVAL_SET_INVALID = 'adjudicator_eval_set_invalid'
#: fused_memory/reconciliation/consolidation_auto_executor.py::ExecutorFinding.CLOSURE_FAILED_REVERT_FAILED
CLOSURE_FAILED_REVERT_FAILED = 'closure_failed_revert_failed'
#: fused_memory/reconciliation/consolidation_adjudicator.py::Decision.proceed
PROCEED_DECISION = 'proceed'
#: The severity consolidation_auto_executor.py files a record needing action at.
BLOCKING_SEVERITY = 'blocking'
#: fused_memory/reconciliation/consolidation_proposal.py::ProposalState, partitioned for the alarm.
#: Rejected is PRD rho1's review set; the unruled states record no ruling on the row.
REJECTED_STATES = frozenset({'refused', 'dropped', 'unresolved', 'reverted'})
ACCEPTED_STATES = frozenset({'addressed', 'dry_run'})
UNRULED_STATES = frozenset({'proposed', 'superseded', 'gated'})


class Check(StrEnum):
    CODE_LIVE = 'code-live'
    LIVE_CLEAN = 'live-clean'
    REJECTIONS = 'rejections'


class Verdict(StrEnum):
    PASS = 'pass'
    FAIL = 'fail'


class Reason(StrEnum):
    LEDGER_UNREADABLE = 'ledger_unreadable'
    PROJECT_UNRESOLVED = 'project_unresolved'
    NO_PRODUCER = 'no_producer'
    IDENTITY_PUBLISHED = 'identity_published'
    IDENTITY_ABSENT = 'identity_absent'
    NO_EXECUTOR_STATS = 'no_executor_stats'
    NOT_LIVE = 'not_live'
    NO_PASS_CALIBRATION = 'no_pass_calibration'
    QUEUE_UNREADABLE = 'queue_unreadable'
    OPEN_RECORD = 'open_record'
    LIVE_AND_CLEAN = 'live_and_clean'
    THRESHOLDS_UNREADABLE = 'thresholds_unreadable'
    TOO_FEW_RULED = 'too_few_ruled'
    THRESHOLDS_HOLD = 'thresholds_hold'
    REJECTED_SHARE = 'rejected_share'
    REASON_CODE_REJECTIONS = 'reason_code_rejections'
    MEMBERS_KEY_FRESH_REJECTIONS = 'members_key_fresh_rejections'
    OPEN_BLOCKING_RECORDS = 'open_blocking_records'


class SubjectKind(StrEnum):
    """What the executor files a watched finding against: its ``affected`` id."""

    IDENTITY = 'identity'
    TOPIC = 'topic'


@dataclass(frozen=True)
class WatchedFinding:
    name: str
    subject_kind: SubjectKind


#: The records whose being open fails live-clean (PRD gate phi).
WATCHED_FINDINGS: tuple[WatchedFinding, ...] = (
    WatchedFinding(CALIBRATION_STALLED, SubjectKind.IDENTITY),
    WatchedFinding(EVAL_SET_INVALID, SubjectKind.IDENTITY),
    WatchedFinding(CLOSURE_FAILED_REVERT_FAILED, SubjectKind.TOPIC),
)


class ProducerState(StrEnum):
    WRITTEN = 'written'
    NO_PRODUCER = 'no_producer'


@dataclass(frozen=True)
class CheckResult:
    check: Check
    verdict: Verdict
    reasons: tuple[Reason, ...]
    producers: Mapping[str, ProducerState] = field(default_factory=dict)
    read: Mapping[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return EXIT_PASS if self.verdict is Verdict.PASS else EXIT_FAIL

    def to_json_line(self) -> str:
        return json.dumps(
            {
                'check': self.check,
                'verdict': self.verdict,
                'reasons': list(self.reasons),
                'producers': dict(self.producers),
                'read': dict(self.read),
            },
            sort_keys=True,
            default=str,
        )


# --------------------------------------------------------------------------- #
# Reading the ledger
# --------------------------------------------------------------------------- #


class LedgerUnreadable(Exception):
    """The ledger cannot be found or read: no main checkout, no file, no recon_ledger table, or a SQLite error."""


def open_ledger_readonly(db_path: Path) -> sqlite3.Connection:
    """A read-only connection to *db_path*, refused before any open unless it holds a recon_ledger table."""
    if not db_path.is_file():
        raise LedgerUnreadable(f'{db_path}: no such file')
    try:
        conn = connect_readonly(db_path)
    except sqlite3.Error as exc:
        raise _sqlite_failure(db_path, exc) from exc
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'recon_ledger'",
        ).fetchone()
    except sqlite3.Error as exc:
        conn.close()
        raise _sqlite_failure(db_path, exc) from exc
    if table is None:
        conn.close()
        raise LedgerUnreadable(f'{db_path}: no recon_ledger table, so this is not a recon ledger')
    return conn


def _sqlite_failure(db_path: Path, exc: sqlite3.Error) -> LedgerUnreadable:
    return LedgerUnreadable(f'{db_path}: {type(exc).__name__}: {exc}')


@dataclass(frozen=True)
class Stage1Summary:
    run_id: str
    created_at: str
    stats: Mapping[str, Any]

    @property
    def identity(self) -> str | None:
        value = self.stats.get(IDENTITY_STAT)
        return value if isinstance(value, str) and value else None


def read_stage1_summaries(
    conn: sqlite3.Connection, project_id: str, limit: int | None = SUMMARY_WINDOW,
) -> tuple[Stage1Summary, ...]:
    """The project's newest *limit* Stage 1 summaries (None: all of them), newest first."""
    rows = conn.execute(
        'SELECT run_id, created_at, payload_json FROM recon_ledger '
        'WHERE project_id = ? AND record_kind = ? AND flag_type = ? AND state = ? '
        'ORDER BY created_at DESC, run_id DESC LIMIT ?',
        (project_id, CYCLE_SUMMARY_KIND, STAGE1_FLAG_TYPE, SUMMARY_STATE, -1 if limit is None else limit),
    ).fetchall()
    return tuple(
        Stage1Summary(run_id=run_id, created_at=created_at, stats=_summary_stats(payload_json))
        for run_id, created_at, payload_json in rows
    )


def _summary_stats(payload_json: str) -> Mapping[str, Any]:
    """The payload's stats object; an undecodable payload or a non-object reads as none."""
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError):
        return {}
    stats = payload.get('stats') if isinstance(payload, dict) else None
    return stats if isinstance(stats, dict) else {}


@dataclass(frozen=True)
class ExecutorSummary:
    """The newest Stage 1 summary the executor filled: the identity it ran and the mode it reported."""

    run_id: str
    identity: str
    mode: str | None


def executor_summary(summaries: Sequence[Stage1Summary]) -> ExecutorSummary | None:
    """The newest of *summaries* carrying an identity; None when none does."""
    for summary in summaries:
        identity = summary.identity
        if identity is not None:
            mode = summary.stats.get(MODE_STAT)
            return ExecutorSummary(
                run_id=summary.run_id, identity=identity, mode=mode if isinstance(mode, str) else None,
            )
    return None


def calibration_state(conn: sqlite3.Connection, identity: str) -> str | None:
    """The state of *identity*'s calibration row; None when it has none."""
    row = conn.execute(
        'SELECT state FROM recon_ledger '
        "WHERE project_id = ? AND record_kind = ? AND task_id = '' AND flag_type = ? AND run_id = ''",
        (SERVICE_SCOPE_PROJECT_ID, RECORD_KIND_ADJUDICATOR_CALIBRATION, identity),
    ).fetchone()
    return None if row is None else row[0]


def calibration_identities(conn: sqlite3.Connection) -> frozenset[str]:
    """Every identity holding a calibration row: the calibration producer's whole output."""
    rows = conn.execute(
        'SELECT flag_type FROM recon_ledger WHERE project_id = ? AND record_kind = ?',
        (SERVICE_SCOPE_PROJECT_ID, RECORD_KIND_ADJUDICATOR_CALIBRATION),
    ).fetchall()
    return frozenset(flag_type for (flag_type,) in rows)


def proposal_topics(conn: sqlite3.Connection, project_id: str) -> frozenset[str]:
    rows = conn.execute(
        'SELECT DISTINCT flag_type FROM recon_ledger WHERE project_id = ? AND record_kind = ?',
        (project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL),
    ).fetchall()
    return frozenset(flag_type for (flag_type,) in rows)


# --------------------------------------------------------------------------- #
# Reading the recon queue
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, order=True)
class OpenRecord:
    id: str
    finding: str
    subject: str


def watched_subjects(conn: sqlite3.Connection, project_id: str) -> Mapping[SubjectKind, frozenset[str]]:
    """Every id the ledger names that a watched finding can be filed against.

    Identities: every one the project's Stage 1 summaries published and every
    calibrated one. Topics: ``<project>:<topic>`` of every proposal row of the
    project. A record whose subject no retained row names is not seen.
    """
    published = (summary.identity for summary in read_stage1_summaries(conn, project_id, limit=None))
    return {
        SubjectKind.IDENTITY: frozenset(identity for identity in published if identity is not None)
        | calibration_identities(conn),
        SubjectKind.TOPIC: frozenset(f'{project_id}:{topic}' for topic in proposal_topics(conn, project_id)),
    }


def pending_executor_records(queue_dir: Path) -> tuple[Escalation, ...] | None:
    """The pending records filed under REFUSED_CATEGORY; None when no queue exists.

    The queue is never opened then, since EscalationQueue creates its directory.
    """
    if not queue_dir.is_dir():
        return None
    return tuple(esc for esc in EscalationQueue(queue_dir).get_pending() if esc.category == REFUSED_CATEGORY)


def open_watched_records(
    pending: Sequence[Escalation], subjects: Mapping[SubjectKind, frozenset[str]],
) -> tuple[OpenRecord, ...]:
    """The *pending* records of a watched finding about a *subjects* id.

    A record is matched by the content fingerprint the executor stamps on it
    (consolidation_auto_executor.py::_escalate), never by its prose.
    """
    expected = {
        compute_content_fingerprint(REFUSED_CATEGORY, watched.name, [subject], ''): (watched.name, subject)
        for watched in WATCHED_FINDINGS
        for subject in subjects[watched.subject_kind]
    }
    found = ((esc.id, expected.get(esc.dedupe_fingerprint or '')) for esc in pending)
    return tuple(sorted(
        OpenRecord(id=esc_id, finding=match[0], subject=match[1])
        for esc_id, match in found
        if match is not None
    ))


# --------------------------------------------------------------------------- #
# Reading the rulings
# --------------------------------------------------------------------------- #


class OutcomeUndecodable(ValueError):
    """A proposal row's outcome is not the shape ProposalOutcome.to_payload writes."""


@dataclass(frozen=True)
class RuledProposal:
    """One proposal row the executor ruled on, as the alarm counts it."""

    state: str
    acted_at: datetime
    original: bool
    members_key: str | None
    codes: tuple[str, ...]

    @property
    def rejected(self) -> bool:
        return self.state in REJECTED_STATES


def _strings(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise OutcomeUndecodable(f'{what} is not a list of strings')
    return tuple(value)


def _optional_str(value: object, what: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise OutcomeUndecodable(f'{what} is not a string')
    return value


def _acted_at(value: object) -> datetime:
    try:
        acted_at = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        acted_at = None
    if acted_at is None or acted_at.utcoffset() is None:
        raise OutcomeUndecodable(f'acted_at {value!r} is not an ISO-8601 time with an offset')
    return acted_at


def _adjudication_code(adjudication: object) -> tuple[str, ...]:
    """The adjudicator's reason code when it did not proceed."""
    if adjudication is None:
        return ()
    if not isinstance(adjudication, dict):
        raise OutcomeUndecodable('adjudication is not an object')
    decision, code = adjudication.get('decision'), adjudication.get('reason_code')
    if not isinstance(decision, str) or not isinstance(code, str):
        raise OutcomeUndecodable('adjudication carries no decision and reason_code')
    return () if decision == PROCEED_DECISION else (code,)


def ruled_proposal(payload_json: str) -> RuledProposal | None:
    """The row's ruling; None while it has none (no outcome, or an unruled state)."""
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError) as exc:
        raise OutcomeUndecodable(f'payload is not JSON: {exc}') from exc
    outcome = payload.get('outcome') if isinstance(payload, dict) else None
    if outcome is None:
        return None
    if not isinstance(outcome, dict):
        raise OutcomeUndecodable('outcome is not an object')
    state = outcome.get('state')
    if state in UNRULED_STATES:
        return None
    if state not in REJECTED_STATES | ACCEPTED_STATES:
        raise OutcomeUndecodable(f'state {state!r} is no ProposalState this script classifies')
    return RuledProposal(
        state=state,
        acted_at=_acted_at(outcome.get('acted_at')),
        original=outcome.get('reused_from') is None,
        members_key=_optional_str(outcome.get('members_key'), 'members_key'),
        codes=_strings(outcome.get('reason_codes'), 'reason_codes') + _adjudication_code(outcome.get('adjudication')),
    )


@dataclass(frozen=True)
class Rulings:
    ruled: tuple[RuledProposal, ...]
    rows: int
    undecodable: int


def read_rulings(conn: sqlite3.Connection, project_id: str) -> Rulings:
    """Every retained proposal row of the project that carries a ruling."""
    rows = conn.execute(
        'SELECT payload_json FROM recon_ledger WHERE project_id = ? AND record_kind = ?',
        (project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL),
    ).fetchall()
    ruled: list[RuledProposal] = []
    undecodable = 0
    for (payload_json,) in rows:
        try:
            ruling = ruled_proposal(payload_json)
        except OutcomeUndecodable:
            undecodable += 1
            continue
        if ruling is not None:
            ruled.append(ruling)
    return Rulings(ruled=tuple(ruled), rows=len(rows), undecodable=undecodable)


# --------------------------------------------------------------------------- #
# The rejection alarm's thresholds
# --------------------------------------------------------------------------- #


class ThresholdsUnreadable(Exception):
    """The thresholds file is missing, or is not exactly the flat ``key: number`` mapping of :class:`Thresholds`."""


def _count(minimum: int) -> Any:
    return field(metadata={'minimum': minimum})


def _share() -> Any:
    return field(metadata={'share': True})


@dataclass(frozen=True)
class Thresholds:
    """The rejection alarm's figures; an alarm fires at >= its value (PRD rho2)."""

    window_days: int = _count(minimum=1)
    min_ruled_proposals: int = _count(minimum=0)
    rejected_share_alarm: float = _share()
    reason_code_original_rejections_alarm: int = _count(minimum=1)
    members_key_fresh_rejections_alarm: int = _count(minimum=1)
    open_blocking_records_alarm: int = _count(minimum=1)

    def __post_init__(self) -> None:
        for spec in dataclasses.fields(self):
            value = getattr(self, spec.name)
            if spec.metadata.get('share'):
                valid = isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1
                wanted = 'a share in [0, 1]'
            else:
                minimum = spec.metadata['minimum']
                valid = type(value) is int and value >= minimum
                wanted = f'an integer >= {minimum}'
            if not valid:
                raise ValueError(f'{spec.name}: {value!r} is not {wanted}')


_BLANK_OR_COMMENT = re.compile(r'[ \t]*(?:#.*)?')
#: Spaces only: PyYAML refuses a tab beside a value, so a tab here would read a line YAML cannot.
_ENTRY = re.compile(r'(?P<key>[A-Za-z_][A-Za-z0-9_]*): +(?P<value>[^\s#]+)(?: +#.*)? *')
_INTEGER = re.compile(r'-?(?:0|[1-9][0-9]*)')
_DECIMAL = re.compile(r'-?(?:[0-9]+\.[0-9]*|\.[0-9]+)')


@dataclass(frozen=True)
class _Entry:
    lineno: int
    text: str


def _integer(path: Path, entries: Mapping[str, _Entry], key: str) -> int:
    entry = entries[key]
    if not _INTEGER.fullmatch(entry.text):
        raise ThresholdsUnreadable(f'{path}: line {entry.lineno}: {key}: {entry.text!r} is not an integer')
    return int(entry.text)


def _decimal(path: Path, entries: Mapping[str, _Entry], key: str) -> float:
    entry = entries[key]
    if not (_INTEGER.fullmatch(entry.text) or _DECIMAL.fullmatch(entry.text)):
        raise ThresholdsUnreadable(f'{path}: line {entry.lineno}: {key}: {entry.text!r} is not a number')
    return float(entry.text)


def _entries(path: Path) -> dict[str, _Entry]:
    """Every ``key: value`` line of *path*; any other line but a blank or a ``#`` comment is refused."""
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise ThresholdsUnreadable(f'{path}: {type(exc).__name__}: {exc}') from exc
    entries: dict[str, _Entry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _BLANK_OR_COMMENT.fullmatch(line):
            continue
        entry = _ENTRY.fullmatch(line)
        if entry is None:
            raise ThresholdsUnreadable(f'{path}: line {lineno}: not a `key: number` line: {line!r}')
        if entry['key'] in entries:
            raise ThresholdsUnreadable(f'{path}: line {lineno}: {entry["key"]}: duplicate key')
        entries[entry['key']] = _Entry(lineno=lineno, text=entry['value'])
    expected = {spec.name for spec in dataclasses.fields(Thresholds)}
    unknown, missing = sorted(entries.keys() - expected), sorted(expected - entries.keys())
    if unknown or missing:
        raise ThresholdsUnreadable(f'{path}: unknown keys {unknown}, missing keys {missing}')
    return entries


def read_thresholds(path: Path) -> Thresholds:
    """The thresholds in *path*, which may hold only blank lines, ``#`` comments and ``key: number`` lines.

    A subset of YAML the standard library can read: every :class:`Thresholds`
    field exactly once, nothing else.
    """
    entries = _entries(path)
    try:
        return Thresholds(
            window_days=_integer(path, entries, 'window_days'),
            min_ruled_proposals=_integer(path, entries, 'min_ruled_proposals'),
            rejected_share_alarm=_decimal(path, entries, 'rejected_share_alarm'),
            reason_code_original_rejections_alarm=_integer(path, entries, 'reason_code_original_rejections_alarm'),
            members_key_fresh_rejections_alarm=_integer(path, entries, 'members_key_fresh_rejections_alarm'),
            open_blocking_records_alarm=_integer(path, entries, 'open_blocking_records_alarm'),
        )
    except ValueError as exc:
        raise ThresholdsUnreadable(f'{path}: {exc}') from exc


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Target:
    ledger: Path
    queue_dir: Path
    project_id: str


def _summaries_read(summaries: Sequence[Stage1Summary], found: ExecutorSummary | None) -> dict[str, Any]:
    return {
        'summaries': [summary.run_id for summary in summaries],
        'executor_summary': None if found is None else found.run_id,
        'identity': None if found is None else found.identity,
    }


def code_live(found: ExecutorSummary | None) -> CheckResult:
    published = found is not None
    return CheckResult(
        check=Check.CODE_LIVE,
        verdict=Verdict.PASS if published else Verdict.FAIL,
        reasons=(Reason.IDENTITY_PUBLISHED if published else Reason.IDENTITY_ABSENT,),
    )


def _written(found: bool) -> ProducerState:
    return ProducerState.WRITTEN if found else ProducerState.NO_PRODUCER


def live_clean(conn: sqlite3.Connection, target: Target, executor: ExecutorSummary) -> CheckResult:
    state = calibration_state(conn, executor.identity)
    subjects = watched_subjects(conn, target.project_id)
    pending = pending_executor_records(target.queue_dir)
    records = () if pending is None else open_watched_records(pending, subjects)
    failed = tuple(
        reason
        for reason, fails in (
            (Reason.NOT_LIVE, executor.mode != LIVE_MODE),
            (Reason.NO_PASS_CALIBRATION, state != PASS_STATE),
            (Reason.QUEUE_UNREADABLE, pending is None),
            (Reason.OPEN_RECORD, bool(records)),
        )
        if fails
    )
    return CheckResult(
        check=Check.LIVE_CLEAN,
        verdict=Verdict.FAIL if failed else Verdict.PASS,
        reasons=failed or (Reason.LIVE_AND_CLEAN,),
        producers={
            'calibrations': _written(bool(calibration_identities(conn))),
            'queue': _written(pending is not None),
        },
        read={
            'mode': executor.mode,
            'calibration_state': state,
            'open_records': [dataclasses.asdict(record) for record in records],
            'queue_dir': str(target.queue_dir),
            'watched_identities': sorted(subjects[SubjectKind.IDENTITY]),
            'watched_topic_count': len(subjects[SubjectKind.TOPIC]),
        },
    )


@dataclass(frozen=True)
class RejectionDigest:
    """Every figure the alarm compares, over the rulings acted on in the window ending at *now*."""

    window_start: datetime
    ruled: int
    rejected: int
    original_rejections_by_code: Mapping[str, int]
    members_keys_at_alarm: Mapping[str, int]
    open_blocking_records: tuple[str, ...]

    @property
    def rejected_share(self) -> float | None:
        return self.rejected / self.ruled if self.ruled else None

    @classmethod
    def of(
        cls,
        ruled: Sequence[RuledProposal],
        *,
        blocking: Sequence[Escalation],
        thresholds: Thresholds,
        now: datetime,
    ) -> RejectionDigest:
        """The members_key count spans every retained row: inside one memo window a repeat is a copy."""
        window_start = now - timedelta(days=thresholds.window_days)
        windowed = [ruling for ruling in ruled if window_start <= ruling.acted_at <= now]
        originals = [ruling for ruling in windowed if ruling.rejected and ruling.original]
        keys = Counter(
            ruling.members_key for ruling in ruled
            if ruling.rejected and ruling.original and ruling.members_key is not None
        )
        return cls(
            window_start=window_start,
            ruled=len(windowed),
            rejected=sum(ruling.rejected for ruling in windowed),
            original_rejections_by_code=dict(sorted(Counter(
                code for ruling in originals for code in ruling.codes
            ).items())),
            members_keys_at_alarm={
                key: count for key, count in sorted(keys.items())
                if count >= thresholds.members_key_fresh_rejections_alarm
            },
            open_blocking_records=tuple(sorted(esc.id for esc in blocking)),
        )

    def tripped(self, thresholds: Thresholds) -> tuple[Reason, ...]:
        share = self.rejected_share
        return tuple(
            reason
            for reason, trips in (
                (Reason.REJECTED_SHARE, share is not None and share >= thresholds.rejected_share_alarm),
                (
                    Reason.REASON_CODE_REJECTIONS,
                    any(
                        count >= thresholds.reason_code_original_rejections_alarm
                        for count in self.original_rejections_by_code.values()
                    ),
                ),
                (Reason.MEMBERS_KEY_FRESH_REJECTIONS, bool(self.members_keys_at_alarm)),
                (
                    Reason.OPEN_BLOCKING_RECORDS,
                    len(self.open_blocking_records) >= thresholds.open_blocking_records_alarm,
                ),
            )
            if trips
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            'window_start': self.window_start.isoformat(),
            'ruled': self.ruled,
            'rejected': self.rejected,
            'rejected_share': self.rejected_share,
            'original_rejections_by_code': dict(self.original_rejections_by_code),
            'members_keys_at_alarm': dict(self.members_keys_at_alarm),
            'open_blocking_records': list(self.open_blocking_records),
        }


def rejections(
    conn: sqlite3.Connection,
    target: Target,
    executor: ExecutorSummary,
    *,
    now: datetime,
    thresholds_path: Path,
) -> CheckResult:
    """The monthly alarm: it holds while the executor reports the service not live.

    Else the recon queue must be readable and every threshold must hold.
    """
    read: dict[str, Any] = {'mode': executor.mode, 'thresholds': str(thresholds_path)}
    if executor.mode != LIVE_MODE:
        return CheckResult(check=Check.REJECTIONS, verdict=Verdict.PASS, reasons=(Reason.NOT_LIVE,), read=read)
    try:
        thresholds = read_thresholds(thresholds_path)
    except ThresholdsUnreadable as exc:
        return CheckResult(
            check=Check.REJECTIONS,
            verdict=Verdict.FAIL,
            reasons=(Reason.THRESHOLDS_UNREADABLE,),
            read={**read, 'thresholds_error': str(exc)},
        )
    rulings = read_rulings(conn, target.project_id)
    pending = pending_executor_records(target.queue_dir)
    blocking = [
        esc for esc in pending or ()
        if esc.severity == BLOCKING_SEVERITY and esc.project_id == target.project_id
    ]
    digest = RejectionDigest.of(rulings.ruled, blocking=blocking, thresholds=thresholds, now=now)
    too_few = digest.ruled < thresholds.min_ruled_proposals
    tripped = () if too_few else digest.tripped(thresholds)
    failed = ((Reason.QUEUE_UNREADABLE,) if pending is None else ()) + tripped
    holding = Reason.TOO_FEW_RULED if too_few else Reason.THRESHOLDS_HOLD
    return CheckResult(
        check=Check.REJECTIONS,
        verdict=Verdict.FAIL if failed else Verdict.PASS,
        reasons=failed or (holding,),
        producers={'proposals': _written(rulings.rows > 0), 'queue': _written(pending is not None)},
        read={
            **read,
            'digest': {
                **digest.to_payload(),
                'undecodable': rulings.undecodable,
                'thresholds': dataclasses.asdict(thresholds),
            },
        },
    )


def evaluate(
    check: Check, conn: sqlite3.Connection, target: Target, *, now: datetime, thresholds_path: Path,
) -> CheckResult:
    """*check* over the open ledger.

    A project with no Stage 1 summary fails as ``no_producer``; one whose window
    holds no executor summary fails live-clean and rejections as ``no_executor_stats``.
    """
    summaries = read_stage1_summaries(conn, target.project_id)
    found = executor_summary(summaries)
    base_read = {'ledger': str(target.ledger), 'project_id': target.project_id, **_summaries_read(summaries, found)}
    if not summaries:
        return CheckResult(
            check=check,
            verdict=Verdict.FAIL,
            reasons=(Reason.NO_PRODUCER,),
            producers={'stage1_summaries': ProducerState.NO_PRODUCER},
            read=base_read,
        )
    if check is Check.CODE_LIVE:
        result = code_live(found)
    elif found is None:
        result = CheckResult(check=check, verdict=Verdict.FAIL, reasons=(Reason.NO_EXECUTOR_STATS,))
    elif check is Check.LIVE_CLEAN:
        result = live_clean(conn, target, found)
    else:
        result = rejections(conn, target, found, now=now, thresholds_path=thresholds_path)
    return dataclasses.replace(
        result,
        producers={'stage1_summaries': ProducerState.WRITTEN, **result.producers},
        read={**base_read, **result.read},
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(
        description=(
            'Check the consolidation adjudicator from the recon ledger. '
            'Prints one JSON line; exit 0 = pass, 1 = fail.'
        ),
    )
    parser.add_argument('check', type=Check, choices=list(Check), help='which check to run')
    parser.add_argument(
        '--project-root', default=None,
        help='any path inside a checkout of the fused-memory server whose stores to read; a linked '
        'worktree is followed to its main checkout (default: the main checkout holding this script)',
    )
    parser.add_argument(
        '--project-id', default=None,
        help='the project to check (default: the id of the main checkout --project-root names)',
    )
    parser.add_argument(
        '--thresholds', type=Path, default=DEFAULT_THRESHOLDS,
        help='the rejection alarm thresholds read by `rejections` (default: this checkout\'s '
        'fused-memory/config/consolidation-review.yaml)',
    )
    return parser


class ProjectUnresolved(Exception):
    """No ``--project-id`` was given and none derives from the main checkout."""


def resolve_target(args: argparse.Namespace) -> Target:
    """The main checkout's ledger and the project to check, from ``--project-root``/``--project-id``."""
    try:
        checkout = main_checkout_of(args.project_root) if args.project_root is not None else default_project_root()
    except CheckoutRootError as exc:
        raise LedgerUnreadable(f'cannot locate the ledger: {exc}') from exc
    try:
        project_id = args.project_id if args.project_id is not None else project_id_for_root(checkout)
    except ValueError as exc:
        raise ProjectUnresolved(f'{exc}, or pass --project-id') from exc
    return Target(
        ledger=reconciliation_ledger_db(checkout),
        queue_dir=reconciliation_escalation_queue_dir(checkout),
        project_id=project_id,
    )


def check_target(check: Check, target: Target, *, now: datetime, thresholds_path: Path) -> CheckResult:
    conn = open_ledger_readonly(target.ledger)
    try:
        return evaluate(check, conn, target, now=now, thresholds_path=thresholds_path)
    except sqlite3.Error as exc:
        raise _sqlite_failure(target.ledger, exc) from exc
    finally:
        conn.close()


def _not_run(check: Check, reason: Reason, exc: Exception) -> CheckResult:
    return CheckResult(check=check, verdict=Verdict.FAIL, reasons=(reason,), read={'error': str(exc)})


def run(args: argparse.Namespace, *, now: datetime) -> int:
    """Run the check named in *args* at *now*, print its one JSON line, and return its exit code."""
    check = Check(args.check)
    try:
        target = resolve_target(args)
        result = check_target(check, target, now=now, thresholds_path=args.thresholds)
    except ProjectUnresolved as exc:
        result = _not_run(check, Reason.PROJECT_UNRESOLVED, exc)
    except LedgerUnreadable as exc:
        result = _not_run(check, Reason.LEDGER_UNREADABLE, exc)
    print(result.to_json_line())
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv), now=datetime.now(UTC))


if __name__ == '__main__':
    sys.exit(run_cli(main))
