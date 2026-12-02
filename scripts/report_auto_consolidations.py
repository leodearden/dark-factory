#!/usr/bin/env python3
"""What the auto-consolidation executor did to a project's proposals, read from the recon ledger; undo one.

Lists every ``consolidation_proposal`` row of one project, grouped by what
happened to it (executed, tag-only, dropped, unresolved, refused, dry run, ...),
with the adjudicator's decision on each, and every adjudicator calibration row.
Each row is decoded by fused-memory's own ledger decoders, so the listing never
re-derives a verdict. ``--json`` adds what the adjudicator was shown.

READ-ONLY by default: the ledger is opened through a read-only SQLite URI, and a
missing file is refused before any open, so a listing never creates a ledger.

``--revert <ledger_key>`` is the one write. It takes the key exactly as the
executor's queue records print it and undoes that execution through
``consolidation_auto_executor.py::revert_auto_consolidation`` as
:data:`REVERT_AGENT_ID`, with the non-executed outcome retention of PRD K6. It
refuses before any write unless this process may mutate the store
(``store_mutation_preflight.py::assert_store_mutation_allowed``) and the ledger
already exists. It works while ``consolidation_auto.enabled`` is false.

A row is selected by the time of its last state change (the outcome's
``acted_at``, else its ``created_at``), by default over the last 7 days, or by
``--run-id``, which matches the run that proposed it or the run that acted on
it. Calibration rows belong to no project and are always listed in full. Each
section says whether its producer has ever written for the project, so an
empty selection and a never-written ledger read differently. A row the
library's decoder refuses, proposal or calibration, is listed as undecodable
with the decoder's reason, beside the rest.

The ledger is the fused-memory server's, one file for every project it serves:
``--project-root`` only finds it, and ``--project-id`` picks the project.

EXIT CODES
  0  the selection holds proposal rows
  2  it holds none; usage errors also exit 2, with nothing on stdout
  3  the ledger could not be read (missing file, no recon_ledger table, sqlite error,
     or no main checkout to find it in)
  4  --revert was not performed, or is incomplete
  1  stdout could not be written (shared/src/shared/cli_boundary.py::run_cli)

Design: plans/consolidation-adjudicator-prd.md K6 (the row is a reviewer's whole
input) and N7.

Usage
-----
  python scripts/report_auto_consolidations.py
  python scripts/report_auto_consolidations.py --since 2026-11-01T00:00:00+00:00 --json
  python scripts/report_auto_consolidations.py --run-id <recon run id>
  python scripts/report_auto_consolidations.py --revert consolidation_proposal/<topic>/<run_id>
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import sqlite3
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import _checkout as _checkout
from fused_memory.reconciliation.consolidation_adjudicator_calibration import CalibrationRecord
from fused_memory.reconciliation.consolidation_auto_executor import (
    RevertNotAuthorized,
    RevertResult,
    revert_auto_consolidation,
)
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
from fused_memory.reconciliation.recon_ledger import (
    SERVICE_SCOPE_PROJECT_ID,
    ReconLedgerRecord,
    ReconLedgerStore,
)
from fused_memory.utils.store_mutation_preflight import (
    StoreMutationUnavailable,
    assert_store_mutation_allowed,
)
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
EXIT_NOT_REVERTED = 4

#: Who --revert acts as: undoing a consolidation is the curator's role (parent PRD C4).
REVERT_AGENT_ID = 'curator-auto-consolidation-revert'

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


class RevertRefused(Exception):
    """--revert was not performed: nothing was written."""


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
        raise _sqlite_failure(db_path, exc) from exc


def _sqlite_failure(db_path: Path, exc: sqlite3.Error) -> LedgerUnreadable:
    return LedgerUnreadable(f'{db_path}: {type(exc).__name__}: {exc}')


def open_ledger_readonly(db_path: Path) -> sqlite3.Connection:
    """A read-only connection to *db_path*, refused before any open unless it holds a recon_ledger table."""
    if not db_path.is_file():
        raise LedgerUnreadable(f'{db_path}: no such file; pass --db, or --project-root of a checkout whose ledger exists')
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


def _select(conn: sqlite3.Connection, project_id: str, record_kind: str) -> tuple[ReconLedgerRecord, ...]:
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


def parse_ledger_key(text: str) -> ProposalRef:
    """The row :func:`ledger_key` spelled as *text*; :class:`RevertRefused` for any other spelling."""
    parts = text.split('/')
    if len(parts) != 3 or parts[0] != RECORD_KIND_CONSOLIDATION_PROPOSAL or not all(parts[1:]):
        raise RevertRefused(
            f'{text!r} is not a ledger key; expected {RECORD_KIND_CONSOLIDATION_PROPOSAL}/<topic>/<run_id>, '
            'as the executor\'s queue records print it',
        )
    return ProposalRef(topic=parts[1], run_id=parts[2])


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

    @property
    def label(self) -> str:
        return f'{self.since.isoformat()} .. {self.until.isoformat()}'

    def to_payload(self) -> dict[str, str]:
        return {'since': self.since.isoformat(), 'until': self.until.isoformat()}


@dataclass(frozen=True)
class RunSelection:
    run_id: str

    def holds(self, row: ListedRow) -> bool:
        acted_run_id = None if row.outcome is None else row.outcome.acted_run_id
        return self.run_id in (row.record.run_id, acted_run_id)

    @property
    def label(self) -> str:
        return f'run {self.run_id}'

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


@dataclass(frozen=True)
class ListedCalibration:
    """One calibration row as the library decoded it, or the decoder's refusal of it."""

    record: ReconLedgerRecord
    #: None exactly when the row is undecodable, and then ``decode_error`` says why.
    calibration: CalibrationRecord | None
    decode_error: str | None = None

    @property
    def identity(self) -> str:
        return self.record.flag_type


def decode_calibration(record: ReconLedgerRecord) -> ListedCalibration:
    """*record* decoded by the library; a row it refuses is listed as undecodable, with the reason."""
    try:
        return ListedCalibration(record=record, calibration=CalibrationRecord.from_ledger_record(record))
    except ValueError as exc:
        return ListedCalibration(record=record, calibration=None, decode_error=str(exc))


@dataclass(frozen=True)
class Report:
    """The *selection*'s proposal rows and every calibration row, each with whether its producer has written."""

    ledger: Path
    project_id: str
    selection: Selection
    proposals_producer: ProducerState
    rows: tuple[ListedRow, ...]
    calibrations: tuple[ListedCalibration, ...]

    @property
    def calibrations_producer(self) -> ProducerState:
        return ProducerState.of(self.calibrations)


def build_report(
    *,
    ledger: Path,
    project_id: str,
    selection: Selection,
    rows: Sequence[ListedRow],
    calibrations: Sequence[ListedCalibration],
) -> Report:
    """The listing: the *selection* of *rows*, and every calibration."""
    return Report(
        ledger=ledger,
        project_id=project_id,
        selection=selection,
        proposals_producer=ProducerState.of(rows),
        rows=tuple(row for row in rows if selection.holds(row)),
        calibrations=tuple(calibrations),
    )


def report_payload(report: Report) -> dict[str, Any]:
    """*report* as JSON-ready data, the one place the listing is spelled as a mapping."""
    return {
        'ledger': str(report.ledger),
        'project_id': report.project_id,
        'selection': report.selection.to_payload(),
        'proposals': {
            'producer_state': report.proposals_producer.value,
            'rows': [_row_payload(row) for row in report.rows],
        },
        'calibrations': {
            'producer_state': report.calibrations_producer.value,
            'records': [_calibration_payload(listed) for listed in report.calibrations],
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


def _calibration_payload(listed: ListedCalibration) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'identity': listed.identity,
        'state': listed.record.state,
        'decode_error': listed.decode_error,
    }
    record = listed.calibration
    if record is None:
        payload['payload_json'] = listed.record.payload_json
        return payload
    return {
        **payload,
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


def render_text(report: Report) -> str:
    selected = report.selection.label
    lines = [
        f'recon ledger: {report.ledger}',
        f'project: {report.project_id}',
        f'selection: {selected}',
        '',
    ]
    if report.proposals_producer is ProducerState.NO_PRODUCER:
        lines.append(f'== proposals: {_NO_PRODUCER_TEXT} ==')
    elif not report.rows:
        lines.append(f'== proposals: nothing happened for the selection {selected} ==')
    else:
        lines.append(f'== proposals ({len(report.rows)}) ==')
    for section in _SECTION_ORDER:
        grouped = [row for row in report.rows if row.section is section]
        if grouped:
            lines.append(f'-- {section.value} ({len(grouped)}) --')
            for row in grouped:
                lines.extend(_row_lines(row))
    if report.calibrations_producer is ProducerState.NO_PRODUCER:
        lines.extend(['', f'== calibrations: {_NO_PRODUCER_TEXT} =='])
    else:
        lines.extend(['', f'== calibrations ({len(report.calibrations)}) =='])
    for listed in report.calibrations:
        lines.extend(_calibration_lines(listed))
    return '\n'.join(lines)


def _row_lines(row: ListedRow) -> list[str]:
    record = row.record
    if row.proposal is None:
        return [
            f'  {row.ledger_key}  state {record.state}, created {record.created_at}',
            f'    decode_error: {row.decode_error}',
        ]
    outcome = row.outcome
    if outcome is None:
        return [f'  {row.ledger_key}  proposed {record.created_at}', _member_line(row.proposal, None)]
    lines = [
        f'  {row.ledger_key}  acted {outcome.acted_run_id} at {outcome.acted_at}',
        _member_line(row.proposal, outcome),
        '    reason_codes={} closure_codes={} repaired={} reused_from={} adjudication_reused_from={}'.format(
            or_dash(', '.join(outcome.reason_codes)),
            or_dash(', '.join(outcome.closure_codes)),
            or_dash(', '.join(f'{code}:{"+".join(ids)}' for code, ids in outcome.repaired.items())),
            _ref_text(outcome.reused_from),
            _ref_text(outcome.adjudication_reused_from),
        ),
    ]
    if outcome.canonical_id is not None:
        minted = 'minted' if outcome.canonical_minted else 'incumbent'
        lines.append(f'    canonical: {outcome.canonical_id} ({minted})')
    lines.append(_adjudication_line(outcome.adjudication))
    return lines


def _member_line(proposal: ConsolidationProposal, outcome: ProposalOutcome | None) -> str:
    if outcome is not None and outcome.kept_ids:
        return f'    kept: {", ".join(outcome.kept_ids)}'
    return f'    members: {or_dash(", ".join(proposal.member_ids))}'


def _ref_text(ref: ProposalRef | None) -> str:
    return '-' if ref is None else ledger_key(ref)


def _adjudication_line(record: AdjudicationRecord | None) -> str:
    if record is None:
        return '    adjudication: absent'
    waivers = ', '.join(f'{code}:{subject}' for code, subject in record.waivers)
    return (
        f'    adjudication: decision={record.decision} reason_code={record.reason_code} '
        f'reason={record.reason!r} waivers={or_dash(waivers)} '
        f'identity={record.identity[:IDENTITY_PREFIX_CHARS]} resolved_model={or_dash(record.resolved_model)} '
        f'tokens={or_dash(record.input_tokens)}/{or_dash(record.output_tokens)} '
        f'cost_usd={or_dash(record.cost_usd)}'
    )


def _calibration_lines(listed: ListedCalibration) -> list[str]:
    record = listed.calibration
    if record is None:
        return [
            f'  {listed.identity}',
            f'    state {listed.record.state}, created {listed.record.created_at}',
            f'    decode_error: {listed.decode_error}',
        ]
    return [
        f'  {record.identity}',
        f'    state={record.state.value} attempt={record.attempt} model={record.model} '
        f'resolved_models={or_dash(", ".join(record.resolved_models))} '
        f'failed_bounds={or_dash(", ".join(bound.value for bound in record.failed_bounds))} '
        f'cost_usd={or_dash(record.cost_usd)} wall_time_s={or_dash(record.wall_time_s)}',
    ]


# --------------------------------------------------------------------------- #
# Revert
# --------------------------------------------------------------------------- #


#: Opens the service --revert writes through, wired with the ledger the row was read from.
ServiceOpener = Callable[[ReconLedgerStore], contextlib.AbstractAsyncContextManager[Any]]


@contextlib.asynccontextmanager
async def open_live_service(recon_ledger: ReconLedgerStore) -> AsyncIterator[Any]:
    """The live service over *recon_ledger*, opened FULL for writes and always closed."""
    from fused_memory.config.schema import FusedMemoryConfig
    from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

    async with maintenance_service(
        config=FusedMemoryConfig(), open_as=ServiceOpen.FULL, recon_ledger=recon_ledger,
    ) as (_, service):
        yield service


async def revert(
    *, db_path: Path, project_id: str, ref: ProposalRef, open_service: ServiceOpener,
) -> RevertResult:
    """Undo the execution recorded on *ref*'s row; :class:`RevertRefused` when nothing was written.

    The ledger must already exist (it is probed read-only first, so a revert
    never creates one), and the row is read before the service is opened.
    """
    open_ledger_readonly(db_path).close()
    store = ReconLedgerStore(db_path)
    await store.initialize()
    try:
        row = await store.get_by_identity(
            project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, '', ref.topic, ref.run_id,
        )
        if row is None:
            raise RevertRefused(f'no row {ledger_key(ref)} for project {project_id!r} in {db_path}')
        async with open_service(store) as service:
            retention = timedelta(days=service.config.consolidation_auto.outcome_retention_days)
            try:
                return await revert_auto_consolidation(
                    service, row, agent_id=REVERT_AGENT_ID, retention=retention,
                )
            except (ValueError, RevertNotAuthorized) as exc:
                raise RevertRefused(f'{ledger_key(ref)}: {exc}') from exc
    finally:
        await store.close()


def _revert_payload(ref: ProposalRef, result: RevertResult) -> dict[str, Any]:
    return {'ledger_key': ledger_key(ref), **dataclasses.asdict(result)}


def _render_revert(ref: ProposalRef, result: RevertResult) -> str:
    verdict = 'reverted' if result.reverted else 'NOT fully reverted'
    lines = [
        f'{verdict}: {ledger_key(ref)}',
        f'  canonical_deleted: {or_dash(result.canonical_deleted)}',
        f'  untagged: {or_dash(", ".join(result.untagged))}',
    ]
    lines.extend(f'  failed: {failure}' for failure in result.failures)
    return '\n'.join(lines)


async def _run_revert(args: argparse.Namespace, open_service: ServiceOpener) -> int:
    if any(value is not None for value in (args.since, args.until, args.run_id)):
        return _error(EXIT_USAGE, '--revert undoes one row, so it takes no --since, --until or --run-id')
    try:
        ref = parse_ledger_key(args.revert)
        assert_store_mutation_allowed(operation='report_auto_consolidations --revert')
        db_path = resolve_ledger_path(args)
        project_id = resolve_project_id(args)
        result = await revert(db_path=db_path, project_id=project_id, ref=ref, open_service=open_service)
    except (RevertRefused, StoreMutationUnavailable) as exc:
        return _error(EXIT_NOT_REVERTED, exc)
    except LedgerUnreadable as exc:
        return _error(EXIT_UNREADABLE, exc)
    print(json.dumps(_revert_payload(ref, result), indent=2) if args.as_json else _render_revert(ref, result))
    if not result.reverted:
        return _error(
            EXIT_NOT_REVERTED,
            f'{ledger_key(ref)}: a step failed or the row moved since it was read; '
            'the row stays as it was',
        )
    return EXIT_ROWS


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
        help='any path inside a checkout of the fused-memory server whose recon ledger to read; a linked '
        'worktree is followed to its main checkout (default: the main checkout holding this script). '
        'That one ledger serves every project of its server: select another project\'s rows with '
        '--project-id, not with this flag',
    )
    parser.add_argument(
        '--project-id', default=None,
        help='the project whose rows to list, any project the ledger\'s server serves '
        '(default: the id of the checkout --project-root names)',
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
    parser.add_argument(
        '--revert', default=None, metavar='LEDGER_KEY',
        help='undo one execution, named as consolidation_proposal/<topic>/<run_id>',
    )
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


async def run(
    args: argparse.Namespace, *, now: datetime, open_service: ServiceOpener = open_live_service,
) -> int:
    """The whole run, with the default window ending at *now*; --revert writes through *open_service*."""
    if args.revert is not None:
        return await _run_revert(args, open_service)
    try:
        selection = parse_selection(args, now=now)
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
        calibrations=[decode_calibration(record) for record in read.calibrations],
    )
    print(json.dumps(report_payload(report), indent=2) if args.as_json else render_text(report))
    return EXIT_ROWS if report.rows else EXIT_NO_ROWS


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(build_parser().parse_args(argv), now=datetime.now(UTC)))


if __name__ == '__main__':
    sys.exit(run_cli(main))
