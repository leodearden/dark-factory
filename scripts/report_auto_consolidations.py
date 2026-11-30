#!/usr/bin/env python3
"""What the auto-consolidation executor did to a project's proposals, read from the recon ledger.

Lists every ``consolidation_proposal`` row of one project, grouped by what
happened to it (executed, tag-only, dropped, unresolved, refused, dry run, ...),
with the adjudicator's decision on each, and every adjudicator calibration row.
Each row is decoded by fused-memory's own ledger decoders, so the listing never
re-derives a verdict. ``--json`` adds what the adjudicator was shown.

READ-ONLY by default: the ledger is opened through a read-only SQLite URI, and a
missing file is refused before any open, so a listing never creates a ledger.

A row is selected by the time of its last state change (the outcome's
``acted_at``, else its ``created_at``), by default over the last 7 days, or by
``--run-id``, which matches the run that proposed it or the run that acted on
it. Calibration rows belong to no project and are always listed in full. Each
section says whether its producer has ever written for the project, so an
empty selection and a never-written ledger read differently.

EXIT CODES
  0  the selection holds proposal rows
  2  it holds none; usage errors also exit 2, with nothing on stdout
  3  the ledger could not be read (missing file, no recon_ledger table, sqlite error,
     or no main checkout to find it in)
  1  stdout could not be written (shared/src/shared/cli_boundary.py::run_cli)

Design: plans/consolidation-adjudicator-prd.md K6 (the row is a reviewer's whole
input) and N7.

Usage
-----
  python scripts/report_auto_consolidations.py
  python scripts/report_auto_consolidations.py --since 2026-11-01T00:00:00+00:00 --json
  python scripts/report_auto_consolidations.py --run-id <recon run id>
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import _checkout as _checkout
from fused_memory.reconciliation.consolidation_adjudicator_calibration import CalibrationRecord
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_ADJUDICATOR_CALIBRATION,
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    AdjudicationRecord,
    ConsolidationProposal,
    ProposalOutcome,
    ProposalRef,
    ProposalState,
    from_ledger_record,
    outcome_from_record,
)
from fused_memory.reconciliation.recon_ledger import SERVICE_SCOPE_PROJECT_ID, ReconLedgerRecord
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.project_id import project_id_for_root
from shared.project_layout import (
    CheckoutRootError,
    default_project_root,
    main_checkout_of,
    reconciliation_ledger_db,
)
from shared.sqlite_readonly import connect_readonly

EXIT_ROWS = 0
EXIT_NO_ROWS = 2
EXIT_USAGE = 2
EXIT_UNREADABLE = 3

DEFAULT_WINDOW = timedelta(days=7)

#: How much of an adjudicator identity (a sha256 hex digest) the text listing shows.
IDENTITY_PREFIX_CHARS = 12

_LEDGER_COLUMNS = tuple(field.name for field in dataclasses.fields(ReconLedgerRecord))


# --------------------------------------------------------------------------- #
# Reading and decoding
# --------------------------------------------------------------------------- #


class UsageError(Exception):
    """The arguments ask for something this script cannot do."""


class LedgerUnreadable(Exception):
    """The ledger file is missing, holds no recon_ledger table, or SQLite failed reading it."""


@dataclass(frozen=True)
class LedgerRead:
    proposals: tuple[ReconLedgerRecord, ...]
    calibrations: tuple[ReconLedgerRecord, ...]


def read_ledger(db_path: Path, project_id: str) -> LedgerRead:
    """The project's proposal rows and the service-scope calibration rows, read-only."""
    try:
        conn = open_ledger_readonly(db_path)
        try:
            return LedgerRead(
                proposals=_select(conn, project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL),
                calibrations=_select(conn, SERVICE_SCOPE_PROJECT_ID, RECORD_KIND_ADJUDICATOR_CALIBRATION),
            )
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise LedgerUnreadable(f'{db_path}: {type(exc).__name__}: {exc}') from exc


def open_ledger_readonly(db_path: Path) -> sqlite3.Connection:
    """A read-only connection to *db_path*, refused before any open unless it holds a recon_ledger table."""
    if not db_path.is_file():
        raise LedgerUnreadable(f'{db_path}: no such file; pass --db, or --project-root of a checkout whose ledger exists')
    conn = connect_readonly(db_path)
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'recon_ledger'",
        ).fetchone()
    except BaseException:
        conn.close()
        raise
    if table is None:
        conn.close()
        raise LedgerUnreadable(f'{db_path}: no recon_ledger table, so this is not a recon ledger')
    return conn


def _select(conn: Any, project_id: str, record_kind: str) -> tuple[ReconLedgerRecord, ...]:
    rows = conn.execute(
        f'SELECT {", ".join(_LEDGER_COLUMNS)} FROM recon_ledger '
        'WHERE project_id = ? AND record_kind = ? ORDER BY created_at, flag_type, run_id',
        (project_id, record_kind),
    ).fetchall()
    return tuple(ReconLedgerRecord(**dict(zip(_LEDGER_COLUMNS, row, strict=True))) for row in rows)


class Section(StrEnum):
    """The listing's groups that are not a stored state; every other group is a ProposalState."""

    EXECUTION = 'execution'
    TAG_ONLY = 'tag_only'
    PENDING = 'pending'
    UNDECODABLE = 'undecodable'


RowSection = Section | ProposalState

_SECTION_ORDER: tuple[RowSection, ...] = (
    Section.EXECUTION,
    Section.TAG_ONLY,
    *(state for state in ProposalState if state is not ProposalState.PROPOSED),
    Section.PENDING,
    Section.UNDECODABLE,
)


@dataclass(frozen=True)
class ListedRow:
    """One proposal row as the library decoded it, or the decoder's refusal of it."""

    record: ReconLedgerRecord
    section: RowSection
    proposal: ConsolidationProposal | None
    outcome: ProposalOutcome | None
    #: The row's last state change: its outcome's ``acted_at``, else its ``created_at``.
    #: None only for an undecodable row whose ``created_at`` is not a time either.
    changed_at: datetime | None
    decode_error: str | None = None

    @property
    def ledger_key(self) -> str:
        return ledger_key(ProposalRef.from_record(self.record))


def ledger_key(ref: ProposalRef) -> str:
    """The executor's queue-record spelling of a proposal row: ``consolidation_proposal/<topic>/<run_id>``."""
    return f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{ref.topic}/{ref.run_id}'


def decode_row(record: ReconLedgerRecord) -> ListedRow:
    """*record* decoded by the library; a row it refuses is listed as undecodable, with the reason."""
    try:
        outcome = outcome_from_record(record)
        return ListedRow(
            record=record,
            section=_section_of(ProposalState(record.state), outcome),
            proposal=from_ledger_record(record),
            outcome=outcome,
            changed_at=_aware_timestamp(record.created_at if outcome is None else outcome.acted_at),
        )
    except ValueError as exc:
        return ListedRow(
            record=record,
            section=Section.UNDECODABLE,
            proposal=None,
            outcome=None,
            changed_at=_created_at_if_readable(record),
            decode_error=str(exc),
        )


def _created_at_if_readable(record: ReconLedgerRecord) -> datetime | None:
    try:
        return _aware_timestamp(record.created_at)
    except ValueError:
        return None


def _aware_timestamp(text: str) -> datetime:
    """*text* as a timezone-aware datetime; ``ValueError`` for anything else."""
    stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() is None:
        raise ValueError(f'timestamp {text!r} has no UTC offset')
    return stamp


def _section_of(state: ProposalState, outcome: ProposalOutcome | None) -> RowSection:
    if outcome is None:
        return Section.PENDING if state is ProposalState.PROPOSED else state
    if outcome.executed:
        return Section.EXECUTION if outcome.canonical_minted else Section.TAG_ONLY
    return outcome.state


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Window:
    since: datetime
    until: datetime

    def holds(self, row: ListedRow) -> bool:
        """Did *row* last change in this window? A row with no readable time is always shown."""
        return row.changed_at is None or self.since <= row.changed_at <= self.until

    def to_payload(self) -> dict[str, str]:
        return {'since': self.since.isoformat(), 'until': self.until.isoformat()}


@dataclass(frozen=True)
class RunSelection:
    run_id: str

    def holds(self, row: ListedRow) -> bool:
        acted_run_id = None if row.outcome is None else row.outcome.acted_run_id
        return self.run_id in (row.record.run_id, acted_run_id)

    def to_payload(self) -> dict[str, str]:
        return {'run_id': self.run_id}


Selection = Window | RunSelection


def parse_selection(args: argparse.Namespace, *, now: datetime) -> Selection:
    if args.run_id is not None:
        if args.since is not None or args.until is not None:
            raise UsageError('--run-id selects rows by run, so it cannot be combined with --since or --until')
        return RunSelection(args.run_id)
    until = now if args.until is None else args.until
    since = until - DEFAULT_WINDOW if args.since is None else args.since
    if since > until:
        raise UsageError(f'--since {since.isoformat()} is after --until {until.isoformat()}')
    return Window(since=since, until=until)


class ProducerState(StrEnum):
    """Whether a section's producer has ever written a row of its kind for the project."""

    NO_PRODUCER = 'no_producer'
    WRITTEN = 'written'

    @classmethod
    def of(cls, rows: Sequence[object]) -> ProducerState:
        return cls.WRITTEN if rows else cls.NO_PRODUCER


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def build_report(
    *,
    ledger: Path,
    project_id: str,
    selection: Selection,
    rows: Sequence[ListedRow],
    calibrations: Sequence[CalibrationRecord],
) -> dict[str, Any]:
    """The listing as JSON-ready data: the *selection* of *rows*, and every calibration."""
    return {
        'ledger': str(ledger),
        'project_id': project_id,
        'selection': selection.to_payload(),
        'proposals': {
            'producer_state': ProducerState.of(rows).value,
            'rows': [_row_payload(row) for row in rows if selection.holds(row)],
        },
        'calibrations': {
            'producer_state': ProducerState.of(calibrations).value,
            'records': [_calibration_payload(record) for record in calibrations],
        },
    }


def _row_payload(row: ListedRow) -> dict[str, Any]:
    record = row.record
    payload: dict[str, Any] = {
        'ledger_key': row.ledger_key,
        'topic': record.flag_type,
        'run_id': record.run_id,
        'state': record.state,
        'section': row.section.value,
        'created_at': record.created_at,
        'expires_at': record.expires_at,
        'proposal': None if row.proposal is None else _proposal_payload(row.proposal),
        'outcome': None if row.outcome is None else row.outcome.to_payload(),
        'decode_error': row.decode_error,
    }
    if row.decode_error is not None:
        payload['payload_json'] = record.payload_json
    return payload


def _proposal_payload(proposal: ConsolidationProposal) -> dict[str, Any]:
    return {
        'member_ids': list(proposal.member_ids),
        'category': proposal.category,
        'claim': proposal.claim,
        'rationale': proposal.rationale,
        'seeded_from': proposal.seeded_from,
    }


def _calibration_payload(record: CalibrationRecord) -> dict[str, Any]:
    return {
        'identity': record.identity,
        'state': record.state.value,
        'attempt': record.attempt,
        'model': record.model,
        'resolved_models': list(record.resolved_models),
        'failed_bounds': [bound.value for bound in record.failed_bounds],
        'figures': None if record.figures is None else record.figures.to_payload(),
        'cost_usd': record.cost_usd,
        'wall_time_s': record.wall_time_s,
    }


def or_dash(value: object) -> str:
    """*value* as listing text: ``-`` for None or empty text."""
    text = '' if value is None else str(value)
    return text or '-'


_NO_PRODUCER_TEXT = 'no producer has written here'


def render_text(report: Mapping[str, Any]) -> str:
    selection = report['selection']
    selected = (
        f'run {selection["run_id"]}' if 'run_id' in selection
        else f'{selection["since"]} .. {selection["until"]}'
    )
    lines = [
        f'recon ledger: {report["ledger"]}',
        f'project: {report["project_id"]}',
        f'selection: {selected}',
        '',
    ]
    proposals = report['proposals']
    rows = proposals['rows']
    if proposals['producer_state'] == ProducerState.NO_PRODUCER:
        lines.append(f'== proposals: {_NO_PRODUCER_TEXT} ==')
    elif not rows:
        lines.append(f'== proposals: nothing happened for the selection {selected} ==')
    else:
        lines.append(f'== proposals ({len(rows)}) ==')
    for section in _SECTION_ORDER:
        grouped = [row for row in rows if row['section'] == section.value]
        if grouped:
            lines.append(f'-- {section.value} ({len(grouped)}) --')
            for row in grouped:
                lines.extend(_row_lines(row))
    calibrations = report['calibrations']
    records = calibrations['records']
    if calibrations['producer_state'] == ProducerState.NO_PRODUCER:
        lines.extend(['', f'== calibrations: {_NO_PRODUCER_TEXT} =='])
    else:
        lines.extend(['', f'== calibrations ({len(records)}) =='])
    lines.extend(_calibration_line(record) for record in records)
    return '\n'.join(lines)


def _row_lines(row: Mapping[str, Any]) -> list[str]:
    if row['decode_error'] is not None:
        return [
            f'  {row["ledger_key"]}  state {row["state"]}, created {row["created_at"]}',
            f'    decode_error: {row["decode_error"]}',
        ]
    outcome = row['outcome']
    if outcome is None:
        return [f'  {row["ledger_key"]}  proposed {row["created_at"]}', *_member_lines(row, None)]
    lines = [
        f'  {row["ledger_key"]}  acted {outcome["acted_run_id"]} at {outcome["acted_at"]}',
        *_member_lines(row, outcome),
        '    reason_codes={} closure_codes={} repaired={} reused_from={} adjudication_reused_from={}'.format(
            or_dash(', '.join(outcome['reason_codes'])),
            or_dash(', '.join(outcome['closure_codes'])),
            or_dash(', '.join(f'{code}:{"+".join(ids)}' for code, ids in outcome['repaired'].items())),
            _ref_text(outcome['reused_from']),
            _ref_text(outcome['adjudication_reused_from']),
        ),
    ]
    if outcome['canonical_id'] is not None:
        minted = 'minted' if outcome['canonical_minted'] else 'incumbent'
        lines.append(f'    canonical: {outcome["canonical_id"]} ({minted})')
    lines.append(_adjudication_line(outcome['adjudication']))
    return lines


def _member_lines(row: Mapping[str, Any], outcome: Mapping[str, Any] | None) -> list[str]:
    if outcome is not None and outcome['kept_ids']:
        return [f'    kept: {", ".join(outcome["kept_ids"])}']
    return [f'    members: {or_dash(", ".join(row["proposal"]["member_ids"]))}']


def _ref_text(ref: Mapping[str, str] | None) -> str:
    return '-' if ref is None else ledger_key(ProposalRef.from_payload(ref))


def _adjudication_line(adjudication: Mapping[str, Any] | None) -> str:
    if adjudication is None:
        return '    adjudication: absent'
    record = AdjudicationRecord.from_payload(adjudication)
    waivers = ', '.join(f'{code}:{subject}' for code, subject in record.waivers)
    return (
        f'    adjudication: decision={record.decision} reason_code={record.reason_code} '
        f'reason={record.reason!r} waivers={or_dash(waivers)} '
        f'identity={record.identity[:IDENTITY_PREFIX_CHARS]} resolved_model={or_dash(record.resolved_model)} '
        f'tokens={or_dash(record.input_tokens)}/{or_dash(record.output_tokens)} '
        f'cost_usd={or_dash(record.cost_usd)}'
    )


def _calibration_line(record: Mapping[str, Any]) -> str:
    return (
        f'  {record["identity"]}\n'
        f'    state={record["state"]} attempt={record["attempt"]} model={record["model"]} '
        f'resolved_models={or_dash(", ".join(record["resolved_models"]))} '
        f'failed_bounds={or_dash(", ".join(record["failed_bounds"]))} '
        f'cost_usd={or_dash(record["cost_usd"])} wall_time_s={or_dash(record["wall_time_s"])}'
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(
        description=(
            'List what the auto-consolidation executor did, from the recon ledger. '
            'Exit 0 = proposal rows listed, 2 = none.'
        ),
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument('--db', default=None, help='the recon ledger file (default: the main checkout\'s)')
    where.add_argument(
        '--project-root', default=None,
        help='any path inside a checkout of the project; a linked worktree is followed to its main checkout '
        '(default: the main checkout holding this script)',
    )
    parser.add_argument(
        '--project-id', default=None, help='the project whose rows to list (default: the project root\'s id)',
    )
    parser.add_argument(
        '--since', type=_timestamp_arg, default=None,
        help='list rows that changed at or after this ISO-8601 time with an offset (default: 7 days before --until)',
    )
    parser.add_argument(
        '--until', type=_timestamp_arg, default=None,
        help='list rows that changed at or before this ISO-8601 time with an offset (default: now)',
    )
    parser.add_argument('--run-id', default=None, help='list the rows one recon run proposed or acted on')
    parser.add_argument('--json', action='store_true', dest='as_json', help='emit the report as JSON')
    return parser


def _timestamp_arg(text: str) -> datetime:
    try:
        return _aware_timestamp(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'{exc}; give an ISO-8601 time with an offset, e.g. +00:00') from exc


def _main_checkout(args: argparse.Namespace) -> Path:
    """The main checkout of ``--project-root``, else of this script, resolved at use."""
    try:
        if args.project_root is not None:
            return main_checkout_of(args.project_root)
        return default_project_root()
    except CheckoutRootError as exc:
        raise LedgerUnreadable(f'cannot locate the ledger: {exc}; pass --db') from exc


def resolve_ledger_path(args: argparse.Namespace) -> Path:
    """``--db`` as given, else the main checkout's ledger (``is not None``, never truthiness)."""
    if args.db is not None:
        return Path(args.db)
    return reconciliation_ledger_db(_main_checkout(args))


def resolve_project_id(args: argparse.Namespace) -> str:
    if args.project_id is not None:
        return args.project_id
    try:
        return project_id_for_root(_main_checkout(args))
    except ValueError as exc:
        raise LedgerUnreadable(f'{exc}, or pass --project-id') from exc


def _error(code: int, message: object) -> int:
    print(f'error: {message}', file=sys.stderr)
    return code


async def run(args: argparse.Namespace) -> int:
    try:
        selection = parse_selection(args, now=datetime.now(UTC))
    except UsageError as exc:
        return _error(EXIT_USAGE, exc)
    try:
        db_path = resolve_ledger_path(args)
        project_id = resolve_project_id(args)
        read = read_ledger(db_path, project_id)
    except LedgerUnreadable as exc:
        return _error(EXIT_UNREADABLE, exc)
    report = build_report(
        ledger=db_path,
        project_id=project_id,
        selection=selection,
        rows=[decode_row(record) for record in read.proposals],
        calibrations=[CalibrationRecord.from_ledger_record(record) for record in read.calibrations],
    )
    print(json.dumps(report, indent=2) if args.as_json else render_text(report))
    return EXIT_ROWS if report['proposals']['rows'] else EXIT_NO_ROWS


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(build_parser().parse_args(argv)))


if __name__ == '__main__':
    sys.exit(run_cli(main))
