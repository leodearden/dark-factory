#!/usr/bin/env python3
"""What the auto-consolidation executor did to a project's proposals, read from the recon ledger.

Lists every ``consolidation_proposal`` row of one project, grouped by what
happened to it (executed, tag-only, dropped, unresolved, refused, dry run, ...),
with the adjudicator's decision on each, and every adjudicator calibration row.
Each row is decoded by fused-memory's own ledger decoders, so the listing never
re-derives a verdict. ``--json`` adds what the adjudicator was shown.

READ-ONLY by default: the ledger is opened through a read-only SQLite URI.

EXIT CODES
  0  the selection holds proposal rows
  2  it holds none; argparse usage errors also exit 2, with nothing on stdout
  1  stdout could not be written (shared/src/shared/cli_boundary.py::run_cli)

Design: plans/consolidation-adjudicator-prd.md K6 (the row is a reviewer's whole
input) and N7.

Usage
-----
  python scripts/report_auto_consolidations.py
  python scripts/report_auto_consolidations.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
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
from shared.project_layout import default_project_root, reconciliation_ledger_db
from shared.sqlite_readonly import connect_readonly

EXIT_ROWS = 0
EXIT_NO_ROWS = 2

#: How much of an adjudicator identity (a sha256 hex digest) the text listing shows.
IDENTITY_PREFIX_CHARS = 12

_LEDGER_COLUMNS = tuple(field.name for field in dataclasses.fields(ReconLedgerRecord))


# --------------------------------------------------------------------------- #
# Reading and decoding
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LedgerRead:
    proposals: tuple[ReconLedgerRecord, ...]
    calibrations: tuple[ReconLedgerRecord, ...]


def read_ledger(db_path: Path, project_id: str) -> LedgerRead:
    """The project's proposal rows and the service-scope calibration rows, read-only."""
    conn = connect_readonly(db_path)
    try:
        return LedgerRead(
            proposals=_select(conn, project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL),
            calibrations=_select(conn, SERVICE_SCOPE_PROJECT_ID, RECORD_KIND_ADJUDICATOR_CALIBRATION),
        )
    finally:
        conn.close()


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


RowSection = Section | ProposalState

_SECTION_ORDER: tuple[RowSection, ...] = (
    Section.EXECUTION,
    Section.TAG_ONLY,
    *(state for state in ProposalState if state is not ProposalState.PROPOSED),
    Section.PENDING,
)


@dataclass(frozen=True)
class ListedRow:
    record: ReconLedgerRecord
    section: RowSection
    proposal: ConsolidationProposal
    outcome: ProposalOutcome | None

    @property
    def ledger_key(self) -> str:
        return ledger_key(ProposalRef.from_record(self.record))


def ledger_key(ref: ProposalRef) -> str:
    """The executor's queue-record spelling of a proposal row: ``consolidation_proposal/<topic>/<run_id>``."""
    return f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{ref.topic}/{ref.run_id}'


def decode_row(record: ReconLedgerRecord) -> ListedRow:
    outcome = outcome_from_record(record)
    return ListedRow(
        record=record,
        section=_section_of(ProposalState(record.state), outcome),
        proposal=from_ledger_record(record),
        outcome=outcome,
    )


def _section_of(state: ProposalState, outcome: ProposalOutcome | None) -> RowSection:
    if outcome is None:
        return Section.PENDING if state is ProposalState.PROPOSED else state
    if outcome.executed:
        return Section.EXECUTION if outcome.canonical_minted else Section.TAG_ONLY
    return outcome.state


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def build_report(
    *, ledger: Path, project_id: str, rows: Sequence[ListedRow], calibrations: Iterable[CalibrationRecord],
) -> dict[str, Any]:
    return {
        'ledger': str(ledger),
        'project_id': project_id,
        'proposals': {'rows': [_row_payload(row) for row in rows]},
        'calibrations': {'records': [_calibration_payload(record) for record in calibrations]},
    }


def _row_payload(row: ListedRow) -> dict[str, Any]:
    record = row.record
    return {
        'ledger_key': row.ledger_key,
        'topic': record.flag_type,
        'run_id': record.run_id,
        'state': record.state,
        'section': row.section.value,
        'created_at': record.created_at,
        'expires_at': record.expires_at,
        'proposal': {
            'member_ids': list(row.proposal.member_ids),
            'category': row.proposal.category,
            'claim': row.proposal.claim,
            'rationale': row.proposal.rationale,
            'seeded_from': row.proposal.seeded_from,
        },
        'outcome': None if row.outcome is None else row.outcome.to_payload(),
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


def render_text(report: Mapping[str, Any]) -> str:
    lines = [f'recon ledger: {report["ledger"]}', f'project: {report["project_id"]}', '']
    rows = report['proposals']['rows']
    lines.append(f'== proposals ({len(rows)}) ==')
    for section in _SECTION_ORDER:
        grouped = [row for row in rows if row['section'] == section.value]
        if grouped:
            lines.append(f'-- {section.value} ({len(grouped)}) --')
            for row in grouped:
                lines.extend(_row_lines(row))
    records = report['calibrations']['records']
    lines.extend(['', f'== calibrations ({len(records)}) =='])
    lines.extend(_calibration_line(record) for record in records)
    return '\n'.join(lines)


def _row_lines(row: Mapping[str, Any]) -> list[str]:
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
    parser.add_argument('--db', default=None, help='the recon ledger file (default: the main checkout\'s)')
    parser.add_argument('--project-root', default=None, help='a checkout of the project (default: this one)')
    parser.add_argument(
        '--project-id', default=None, help='the project whose rows to list (default: the project root\'s id)',
    )
    parser.add_argument('--since', default=None, help='ISO-8601 timestamp with an offset')
    parser.add_argument('--until', default=None, help='ISO-8601 timestamp with an offset')
    parser.add_argument('--run-id', default=None, help='list the rows one recon run proposed or acted on')
    parser.add_argument('--json', action='store_true', dest='as_json', help='emit the report as JSON')
    return parser


def _project_root(args: argparse.Namespace) -> Path:
    return Path(args.project_root) if args.project_root is not None else default_project_root()


async def run(args: argparse.Namespace) -> int:
    root = _project_root(args)
    db_path = Path(args.db) if args.db is not None else reconciliation_ledger_db(root)
    project_id = args.project_id if args.project_id is not None else project_id_for_root(root)
    read = read_ledger(db_path, project_id)
    rows = [decode_row(record) for record in read.proposals]
    report = build_report(
        ledger=db_path,
        project_id=project_id,
        rows=rows,
        calibrations=[CalibrationRecord.from_ledger_record(record) for record in read.calibrations],
    )
    print(json.dumps(report, indent=2) if args.as_json else render_text(report))
    return EXIT_ROWS if rows else EXIT_NO_ROWS


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(build_parser().parse_args(argv)))


if __name__ == '__main__':
    sys.exit(run_cli(main))
